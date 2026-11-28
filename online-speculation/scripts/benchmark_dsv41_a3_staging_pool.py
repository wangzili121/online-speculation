#!/usr/bin/env python3
"""Time resident Draft image uploads with registered host buffers or a reusable pool."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from models.deepseek_v4_1_flash_a3.config import MAX_LOGIT_ROWS, SAMPLED_FINITE_COLUMN, SAMPLED_IDS_PAD, TP_SIZE
from models.deepseek_v4_1_flash_a3.orthrus_draft.resident import make_draft_input_images
from pypto.backend import BackendType
from pypto.ir import DistributedConfig
from pypto.runtime import ExecutionMode, RunConfig
from pypto.runtime.distributed_runner import DistributedWorker

from benchmark_dsv41_a3_speculation_schedule import distributed_entries


def measure(worker, ranks, block, context, staging, named, pool, warmup, rounds):
    generator = torch.Generator().manual_seed(41128)
    images = staging.images
    images.copy_(torch.randint(0, 256, images.shape, dtype=torch.uint8, generator=generator))
    assert worker._named_host_buffer(images.data_ptr(), images[0].nbytes) is None
    if named is not None:
        named.images.copy_(images)
        assert worker._named_host_buffer(named.images.data_ptr(), images[0].nbytes) is not None
    for rank in ranks:
        staging.bind(worker, rank)
        if named is not None:
            named.devices[rank] = staging.devices[rank]

    uploads = {"per_dispatch": [], "resident_pool": []}
    if named is not None:
        uploads["registered_images"] = []
    outputs = [torch.empty_like(images[0]) for _ in ranks]

    def verify(source_images):
        for rank in ranks:
            out = outputs[rank]
            source = staging.devices[rank]
            worker.copy_from(out.data_ptr(), source.data_ptr, out.nbytes, worker_id=rank)
            assert torch.equal(out, source_images[2 if rank == 0 else 1]), rank

    def run(mode, selected):
        def upload(rank):
            selected.upload(worker, rank, 0)

        start = perf_counter_ns()
        if mode == "resident_pool":
            list(pool.map(upload, ranks))
        else:
            with ThreadPoolExecutor(max_workers=TP_SIZE) as workers:
                list(workers.map(upload, ranks))
        return (perf_counter_ns() - start) / 1000

    modes = tuple(uploads)
    for index in range(warmup + rounds):
        offset = index % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            selected = named if mode == "registered_images" else staging
            selected.images[1:, 0] = 1 + (index * len(modes) + modes.index(mode)) % 255
            elapsed = run(mode, selected)
            verify(selected.images)
            if index >= warmup:
                uploads[mode].append(elapsed)
    return dict(block=block, context_capacity=context, bytes_per_rank=images[0].nbytes, byte_exact=True,
                median_us={mode: median(samples) for mode, samples in uploads.items()}, samples_us=uploads)


def measure_sampled(worker, ranks, named, warmup, rounds):
    temporary = torch.empty_like(named)
    values = torch.arange(named.numel(), dtype=named.dtype).reshape(named.shape)
    values[:, SAMPLED_FINITE_COLUMN] = 1
    device = [worker.alloc_tensor(values.shape, values.dtype, init=values + rank, worker_id=rank)
              for rank in ranks]
    assert worker._named_host_buffer(temporary.data_ptr(), temporary.nbytes) is None
    assert worker._named_host_buffer(named.data_ptr(), named.nbytes) is not None
    cases = []
    for rows in (1, 7, 8, MAX_LOGIT_ROWS):
        for owners in (1, len(ranks)):
            times = {"temporary": [], "registered": []}
            destinations = {"temporary": temporary[:rows], "registered": named[:rows]}
            for index in range(warmup + rounds):
                modes = tuple(times)
                for mode in (modes if index % 2 == 0 else modes[::-1]):
                    result = []
                    dst = destinations[mode]
                    start = perf_counter_ns()
                    for rank in ranks[:owners]:
                        worker.copy_from(dst.data_ptr(), device[rank].data_ptr, dst.nbytes, worker_id=rank)
                        result.append(dst.tolist())
                    elapsed = (perf_counter_ns() - start) / 1000
                    assert result == [(values[:rows] + rank).tolist() for rank in ranks[:owners]]
                    if index >= warmup:
                        times[mode].append(elapsed)
            cases.append(dict(rows=rows, owners=owners, bytes_per_owner=destinations["registered"].nbytes,
                              byte_exact=True, median_us={mode: median(times[mode]) for mode in times},
                              samples_us=times))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", required=True, type=lambda value: [int(x) for x in value.split(",")])
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--registered-images", action="store_true")
    parser.add_argument("--sampled-readback", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count = len(args.devices)
    if count not in (2, TP_SIZE) or len(set(args.devices)) != count or min(args.rounds, args.warmup) < 1:
        parser.error("Provide two or four distinct staging devices and positive sample counts")
    torch.set_num_threads(1)
    ranks = tuple(range(count))
    config = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD,
                       distributed_config=DistributedConfig(device_ids=args.devices, num_sub_workers=0))
    compiled = distributed_entries(count)[0].compile(config=config)
    geometries = [(block, context) for block in (8, 16, 32) for context in (512, 16384)]
    named = {shape: make_draft_input_images(*shape) for shape in geometries} if args.registered_images else {}
    registered = [images.images for images in named.values()]
    if args.sampled_readback:
        sampled = torch.empty((MAX_LOGIT_ROWS, SAMPLED_IDS_PAD), dtype=torch.int32).share_memory_()
        registered.append(sampled)
    cases = []
    with DistributedWorker([compiled], config, persistent=True, inherited_host_tensors=registered) as worker:
        if args.sampled_readback:
            cases = measure_sampled(worker, ranks, sampled, args.warmup, args.rounds)
            scope = "host wall time for sequential D2H copies plus row materialization; no graph run"
        else:
            with ThreadPoolExecutor(TP_SIZE) as pool:
                for block, context in geometries:
                    cases.append(measure(worker, ranks, block, context, make_draft_input_images(block, context),
                                         named.get((block, context)), pool, args.warmup, args.rounds))
            scope = "host wall time from scheduling rank uploads to all copies complete; no graph run"
    report = dict(passed=True, runtime="L3", devices=args.devices, model_tp=TP_SIZE,
                  rounds=args.rounds, warmup=args.warmup, cases=cases,
                  scope=scope)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps([{k: v for k, v in case.items() if k != "samples_us"} for case in cases]), flush=True)


if __name__ == "__main__":
    main()
