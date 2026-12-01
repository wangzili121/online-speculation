#!/usr/bin/env python3
"""Time resident A3 uploads and readbacks with registered host buffers."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import torch
from models.deepseek_v4_1_flash_a3.config import FLASH, MAX_LOGIT_ROWS, SAMPLED_FINITE_COLUMN, SAMPLED_IDS_PAD, TP_SIZE
from models.deepseek_v4_1_flash_a3.host import prepare_prefill_inputs
from models.deepseek_v4_1_flash_a3.orthrus_draft.resident import ResidentDraft, make_draft_input_images
from models.deepseek_v4_1_flash_a3.packed import PackedSession
from models.deepseek_v4_1_flash_a3.replay import DecodeInputs
from models.deepseek_v4_1_flash_a3.utils import prepare_decode_inputs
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
        uploads["registered_pool"] = []
        draft = ResidentDraft.__new__(ResidentDraft)
        draft.inputs, draft.upload_workers, draft.runtime = named, pool, worker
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
        if mode == "registered_pool":
            draft._upload_ranks(ranks, 0)
        elif mode == "resident_pool":
            list(pool.map(upload, ranks))
        else:
            with ThreadPoolExecutor(max_workers=TP_SIZE) as workers:
                list(workers.map(upload, ranks))
        return (perf_counter_ns() - start) / 1000

    modes = tuple(uploads)
    for index in range(warmup + rounds):
        offset = index % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            selected = named if mode.startswith("registered_") else staging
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


def measure_parallel_sampled(worker, ranks, named, warmup, rounds):
    values = torch.arange(named[0].numel(), dtype=torch.int32).reshape(named.shape[1:])
    values[:, SAMPLED_FINITE_COLUMN] = 1
    sources = [worker.alloc_tensor(values.shape, values.dtype, init=values + 500 * rank, worker_id=rank)
               for rank in ranks]
    lengths_by_case = ((1,), (1, 7), (7, 8), (8,) * len(ranks), (1, 7, 8, MAX_LOGIT_ROWS)[:len(ranks)])

    def read(rank, destination):
        worker.copy_from(destination.data_ptr(), sources[rank].data_ptr, destination.nbytes, worker_id=rank)

    cases = []
    with ThreadPoolExecutor(len(ranks)) as pool:
        for lengths in dict.fromkeys(lengths_by_case):
            counts = len(lengths)
            times = {"serial": [], "parallel": []}
            for step in range(warmup + rounds):
                offset = step % (len(ranks) - counts + 1)
                assignment = list(zip(ranks[offset:offset + counts], lengths, strict=True))
                expected = [(values[:n] + 500 * rank).tolist() for rank, n in assignment]
                order = tuple(times)
                for mode in (order if step % 2 == 0 else order[::-1]):
                    named.fill_(-1)
                    mark = perf_counter_ns()
                    if mode == "serial":
                        results = []
                        for rank, n in assignment:
                            destination = named[0, :n]
                            read(rank, destination)
                            results.append(destination.tolist())
                    else:
                        copies = [(rank, named[rank, :n]) for rank, n in assignment]
                        if len(copies) == 1:
                            read(*copies[0])
                        else:
                            transfers = [pool.submit(read, *copy) for copy in copies]
                            wait(transfers)
                            for transfer in transfers:
                                transfer.result()
                        results = [dest.tolist() for _, dest in copies]
                    elapsed = (perf_counter_ns() - mark) / 1000
                    assert results == expected
                    if step >= warmup:
                        times[mode].append(elapsed)
            cases.append(dict(rows_by_owner=lengths, owners=counts, byte_exact=True, samples_us=times,
                              median_us={mode: median(samples) for mode, samples in times.items()}))
    return cases


def measure_capture_upload(worker, pool, ranks, images, capture, block, context, warmup, rounds):
    owner = 0
    for rank in ranks:
        images.bind(worker, rank)
    capture.bind(worker, owner)
    destination = capture.devices[owner]
    source = images.images[2]
    source.copy_(torch.randint(0, 256, source.shape, dtype=torch.uint8, generator=torch.Generator().manual_seed(901)))
    images.images[1].copy_(source.flip(0))
    observed = torch.empty_like(source)
    draft = ResidentDraft.__new__(ResidentDraft)
    draft.inputs, draft.capture_inputs, draft.upload_workers, draft.runtime = images, capture, pool, worker
    samples = {"baseline": [], "direct": []}
    order = tuple(samples)
    for step in range(warmup + rounds):
        for mode in order if step % 2 == 0 else order[::-1]:
            source[0] = (step + order.index(mode)) % 256
            start = perf_counter_ns()
            if mode == "baseline":
                draft._upload_ranks(ranks, owner)
                capture.images[2].copy_(source)
                capture.upload(worker, owner, owner)
            elif len(ranks) == TP_SIZE:
                draft._upload_ranks(ranks, owner, capture_owner=True)
            else:
                pool.submit(images.upload, worker, owner, owner, destination=destination).result()
            elapsed = (perf_counter_ns() - start) / 1000
            worker.copy_from(observed.data_ptr(), destination.data_ptr, observed.nbytes, worker_id=owner)
            assert torch.equal(observed, source)
            for rank in ranks[1:]:
                worker.copy_from(observed.data_ptr(), images.devices[rank].data_ptr, observed.nbytes, worker_id=rank)
                assert torch.equal(observed, images.images[1])
            if step >= warmup:
                samples[mode].append(elapsed)
    return dict(block=block, context=context, byte_exact=True, bytes_per_image=source.nbytes,
                ranks=len(ranks), h2d_bytes={"baseline": source.nbytes * (len(ranks) + 1),
                                            "direct": source.nbytes * len(ranks)},
                median_us={mode: median(vals) for mode, vals in samples.items()}, samples_us=samples)


def make_verify_images(context):
    template = prepare_prefill_inputs(torch.empty(0, FLASH.hidden_size, dtype=torch.bfloat16), 16,
                                      max_seq_len=context, request_slots=2)
    fields = prepare_decode_inputs(template)
    for name in ("freqs_cos", "freqs_sin"):
        del fields[name]
    return DecodeInputs(fields)


def measure_verify_upload(worker, ranks, context, staging, pool, warmup, rounds):
    images = staging.images
    generator = torch.Generator().manual_seed(79962)
    images.copy_(torch.randint(0, 256, images.shape, dtype=torch.uint8, generator=generator))
    assert worker._named_host_buffer(images.data_ptr(), images[0].nbytes) is not None
    for rank in ranks:
        staging.bind(worker, rank)
    baseline = PackedSession(None, 2, context, (16, 16))
    current = PackedSession(None, 2, context, (16, 16), upload_workers=pool)
    sessions = {"baseline": baseline, "current": current}
    out = torch.empty_like(images[0])
    samples = {name: [] for name in sessions}
    order = tuple(sessions)
    for step in range(warmup + rounds):
        for name in order if step % 2 == 0 else order[::-1]:
            images[:, 0] = (step * 7 + order.index(name) * 3) % 255
            session = sessions[name]
            start = perf_counter_ns()
            with session._upload_pool() as workers:
                if name == "baseline":
                    list(workers.map(lambda rank: staging.upload(worker, rank, 0), ranks))
                else:
                    session._copy_ranks(workers, lambda rank: staging.upload(worker, rank, 0), ranks)
            elapsed = (perf_counter_ns() - start) / 1000
            for rank in ranks:
                worker.copy_from(out.data_ptr(), staging.devices[rank].data_ptr, out.nbytes, worker_id=rank)
                assert torch.equal(out, images[2 if rank == 0 else 1]), rank
            if step >= warmup:
                samples[name].append(elapsed)
    return dict(capacity=16, context_capacity=context, request_slots=2, bytes_per_rank=out.nbytes,
                byte_exact=True, median_us={name: median(values) for name, values in samples.items()},
                samples_us=samples)


def measure_teacher(worker, named, warmup, rounds):
    values = torch.randn(named.shape, dtype=named.dtype, generator=torch.Generator().manual_seed(41129))
    logits = worker.alloc_tensor(values.shape, values.dtype, init=values, worker_id=0)
    assert worker._named_host_buffer(named.data_ptr(), named.nbytes) is not None
    graphs = SimpleNamespace(runtime=worker, ranks=(None, [{"logits": logits}]), host_io={})
    target = PackedSession(graphs, 1, 512, (128, 16))
    cases = []
    for threads in (1, 16):
        torch.set_num_threads(threads)
        for counts in ((1,), (3,), (7,), (1, 3, 3), (1,) * 7, (16,)):
            times = {"temporary": [], "registered": []}
            ranges = [(min(index + 1, len(values) - count), count) for index, count in enumerate(counts)]
            expected = [values[row:row + count] for row, count in ranges]
            for step in range(warmup + rounds):
                modes = tuple(times)
                for mode in modes if step % 2 == 0 else modes[::-1]:
                    graphs.host_io = {"logits": named} if mode == "registered" else {}
                    start = perf_counter_ns()
                    chunks = [target._read_logits(0, row, count) for row, count in ranges]
                    elapsed = (perf_counter_ns() - start) / 1000
                    assert all(torch.equal(a, b) for a, b in zip(chunks, expected, strict=True)), (mode, ranges)
                    if step >= warmup:
                        times[mode].append(elapsed)
            cases.append(dict(threads=threads, ranges=ranges, bytes=sum(t.nbytes for t in expected), byte_exact=True,
                              median_us={mode: median(samples) for mode, samples in times.items()}, samples_us=times))
    return cases


def measure_teacher_collection(worker, scratch, bank, warmup, rounds):
    from models.deepseek_v4_1_flash_a3.orthrus_draft.online.loss import PackedTeacherRows, _require_finite_host

    values = torch.randn(scratch.shape, generator=torch.Generator().manual_seed(41129))
    logits = worker.alloc_tensor(values.shape, values.dtype, init=values, worker_id=0)
    graphs = SimpleNamespace(runtime=worker, ranks=(None, [{"logits": logits}]), host_io={"logits": scratch})
    target = PackedSession(graphs, 1, 512, (128, 16))
    output = worker.alloc_tensor(values.shape, values.dtype, worker_id=0)
    cases = []
    for counts, requested in (((1,), 1), ((7,), 7), ((1, 3, 3), 7), ((1,) * 7, 7), ((3, 2), 7), ((16,), 16)):
        expected = torch.cat([values[index + 1:index + 1 + n] if n < 16 else values
                              for index, n in enumerate(counts)])
        times = {"registered_clone_cat": [], "direct": []}
        for step in range(warmup + rounds):
            modes = tuple(times)
            for mode in modes if step % 2 == 0 else modes[::-1]:
                feedback = PackedTeacherRows(SimpleNamespace(rows=requested, position=10),
                                             buffer=bank if mode == "direct" else None)
                started = perf_counter_ns()
                position = 10
                for index, count in enumerate(counts):
                    dst = feedback.destination()
                    chunk = target._read_logits(0, index + 1 if count < 16 else 0, count,
                                                out=dst[:count] if mode == "direct" else None)
                    feedback.append(position, chunk)
                    position += count
                teacher = feedback.logits(finished=True)
                _require_finite_host(teacher)
                worker.copy_to(output.data_ptr, teacher.data_ptr(), teacher.nbytes, worker_id=0)
                elapsed = (perf_counter_ns() - started) / 1000
                assert torch.equal(teacher.view(torch.uint8), expected.view(torch.uint8))
                if mode == "direct":
                    assert teacher.data_ptr() == bank.data_ptr()
                if step >= warmup:
                    times[mode].append(elapsed)
        aligned = torch.empty_like(expected)
        worker.copy_from(aligned.data_ptr(), output.data_ptr, aligned.nbytes, worker_id=0)
        assert torch.equal(aligned.view(torch.uint8), expected.view(torch.uint8))
        cases.append(dict(counts=counts, requested=requested, byte_exact=True, bytes_each_direction=expected.nbytes,
                          median_us={name: median(values) for name, values in times.items()}, samples_us=times))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", required=True, type=lambda value: [int(x) for x in value.split(",")])
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--registered-images", action="store_true")
    parser.add_argument("--sampled-readback", action="store_true")
    parser.add_argument("--parallel-sampled-readback", action="store_true")
    parser.add_argument("--teacher-readback", action="store_true")
    parser.add_argument("--teacher-collection", action="store_true")
    parser.add_argument("--verify-upload", action="store_true")
    parser.add_argument("--capture-upload", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count = len(args.devices)
    teacher_mode = args.teacher_readback or args.teacher_collection
    counts = (1,) if teacher_mode else (1, TP_SIZE) if args.capture_upload else (2, TP_SIZE)
    if count not in counts or len(set(args.devices)) != count or min(args.rounds, args.warmup) < 1:
        parser.error(f"Select {counts} distinct devices for this mode and positive sample counts")
    if sum((args.registered_images, args.sampled_readback, args.teacher_readback, args.teacher_collection,
            args.verify_upload, args.capture_upload, args.parallel_sampled_readback)) > 1:
        parser.error("Choose one benchmark mode")
    torch.set_num_threads(1)
    ranks = tuple(range(count))
    config = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD,
                       distributed_config=DistributedConfig(device_ids=args.devices, num_sub_workers=0))
    compiled = distributed_entries(count)[0].compile(config=config)
    geometries = [(block, context) for block in (8, 16, 32) for context in (512, 16384)]
    named = {shape: make_draft_input_images(*shape) for shape in geometries} if args.registered_images else {}
    registered = [images.images for images in named.values()]
    capture_pairs = {shape: (make_draft_input_images(*shape), make_draft_input_images(*shape))
                     for shape in geometries if args.capture_upload and shape[0] >= 16}
    registered.extend(item.images for pair in capture_pairs.values() for item in pair)
    verify = {context: make_verify_images(context) for context in (512, 16384)} if args.verify_upload else {}
    registered.extend(images.images for images in verify.values())
    if args.sampled_readback:
        sampled = torch.empty((MAX_LOGIT_ROWS, SAMPLED_IDS_PAD), dtype=torch.int32).share_memory_()
        registered.append(sampled)
    if args.parallel_sampled_readback:
        sliced = torch.empty((count, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD), dtype=torch.int32).share_memory_()
        registered.append(sliced)
    if teacher_mode:
        teacher = torch.empty((MAX_LOGIT_ROWS, FLASH.vocab_size), dtype=torch.float32).share_memory_()
        registered.append(teacher)
    if args.teacher_collection:
        bank = torch.empty_like(teacher).share_memory_()
        registered.append(bank)
    cases = []
    with DistributedWorker([compiled], config, persistent=True, inherited_host_tensors=registered) as worker:
        if args.teacher_collection:
            cases = measure_teacher_collection(worker, teacher, bank, args.warmup, args.rounds)
            scope = "committed teacher D2H, retention, finite check and H2D; excludes graphs"
        elif args.teacher_readback:
            cases = measure_teacher(worker, teacher, args.warmup, args.rounds)
            scope = "host wall time for D2H plus ownership of retained full-vocabulary FP32 chunks"
        elif args.sampled_readback:
            cases = measure_sampled(worker, ranks, sampled, args.warmup, args.rounds)
            scope = "host wall time for sequential D2H copies plus row materialization; no graph run"
        elif args.parallel_sampled_readback:
            cases = measure_parallel_sampled(worker, ranks, sliced, args.warmup, args.rounds)
            scope = "host wall time for registered D2H copies plus row materialization on distinct owners; no graph run"
        elif args.capture_upload:
            with ThreadPoolExecutor(TP_SIZE) as pool:
                for (block, context), (staging, capture) in capture_pairs.items():
                    cases.append(measure_capture_upload(worker, pool, ranks, staging, capture, block, context,
                                                        args.warmup, args.rounds))
            scope = "registered H2D on the selected capture owner and TP peers; excludes graph execution"
        elif args.verify_upload:
            with ThreadPoolExecutor(TP_SIZE) as pool:
                for context, images in verify.items():
                    cases.append(measure_verify_upload(worker, ranks, context, images, pool, args.warmup, args.rounds))
            scope = "host wall time for Verify/Decode TP staging uploads; no graph run"
        else:
            with ThreadPoolExecutor(TP_SIZE) as pool:
                for block, context in geometries:
                    cases.append(measure(worker, ranks, block, context, make_draft_input_images(block, context),
                                         named.get((block, context)), pool, args.warmup, args.rounds))
            scope = "host wall time from scheduling rank uploads to all copies complete; no graph run"
    report = dict(passed=True, runtime="L3", devices=args.devices, model_tp=TP_SIZE,
                  rounds=args.rounds, warmup=args.warmup, cases=cases,
                  scope=scope)
    if teacher_mode:
        report.update(dtype=str(teacher.dtype), source_shape=list(teacher.shape), seed=41129)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps([{k: v for k, v in case.items() if k != "samples_us"} for case in cases]), flush=True)


if __name__ == "__main__":
    main()
