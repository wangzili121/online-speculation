#!/usr/bin/env python3
"""Compare per-parameter and packed Adam diagnostic transfers on a resident worker."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import pypto.language as pl
import torch
from pypto.backend import BackendType
from pypto.ir import DistributedConfig
from pypto.runtime import ExecutionMode, RunConfig, StackedDeviceTensor
from pypto.runtime.distributed_runner import DistributedWorker


def worker_entry(world):
    @pl.jit
    def touch(data: pl.InOut[pl.Tensor[[1, 8], pl.FP32]]):
        for _ in pl.spmd(1):
            pl.store(pl.add(pl.load(data, [0, 0], [1, 8]), 1.), [0, 0], data)

    @pl.jit.host
    def entry(data: pl.InOut[pl.Tensor[[world, 1, 8], pl.FP32]]):
        for rank in pl.range(world):
            touch(data[rank], device=rank)
    return entry


def measure(worker, world, layers, warmup, rounds):
    slots = 7 * layers
    shape = (world, slots, 2, 16)
    expected = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
    rank_ids = tuple(range(world))
    allocated = [worker.alloc_tensor(value.shape, value.dtype, init=value, worker_id=rank)
                 for rank, value in enumerate(expected)]
    bank = StackedDeviceTensor(allocated, shape, rank_ids)
    packed = torch.empty_like(expected)
    lanes = (1, 1, world, 1, world, world, world) * layers
    legacy = [(rank, slot, row, expected[rank, slot, row, :8].clone())
              for slot, count in enumerate(lanes) for rank in range(count) for row in range(2)]
    # The original runtime path copies two separately allocated [1,8] records per parameter.
    inputs = [worker.alloc_tensor(value.shape, value.dtype, init=value, worker_id=rank)
              for rank, _, _, value in legacy]
    host = [torch.empty_like(item[-1]) for item in legacy]
    samples = {"per_parameter": [], "packed": []}
    order = tuple(samples)
    for step in range(warmup + rounds):
        for mode in order if step % 2 == 0 else order[::-1]:
            start = perf_counter_ns()
            if mode == "packed":
                worker.copy_stacked_from(bank, packed)
            else:
                for (rank, _, _, _), source, result in zip(legacy, inputs, host, strict=True):
                    worker.copy_from(result.data_ptr(), source.data_ptr, result.nbytes, worker_id=rank)
            elapsed = (perf_counter_ns() - start) / 1000
            if step >= warmup:
                samples[mode].append(elapsed)
            if mode == "packed":
                assert torch.equal(packed, expected)
            else:
                assert all(torch.equal(out, item[-1]) for out, item in zip(host, legacy, strict=True))
        assert all(torch.equal(result, packed[rank, slot, row, :8])
                   for (rank, slot, row, _), result in zip(legacy, host, strict=True))
    return dict(tp=world, layers=layers, exact=True, calls=[len(inputs), world],
                bytes=[sum(value.nbytes for value in host), packed.nbytes],
                median_us={name: median(values) for name, values in samples.items()}, samples_us=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0")
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    devices = [int(device) for device in args.devices.split(",")]
    world = len(devices)
    if world not in (1, 2, 4) or len(set(devices)) != world or min(args.warmup, args.rounds) < 1:
        parser.error("Use one, two or four distinct devices and positive timing settings")
    torch.set_num_threads(1)
    config = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD,
                       distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0))
    graph = worker_entry(world).compile(config=config)
    with DistributedWorker([graph], config, persistent=True) as worker:
        records = [measure(worker, world, layers, args.warmup, args.rounds) for layers in (1, 2, 4)]
    result = dict(passed=True, devices=devices, warmup=args.warmup, rounds=args.rounds,
                  scope="blocking optimizer diagnostics D2H, excluding staging kernels and CPU reduction", cases=records)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps([{k: v for k, v in row.items() if k != "samples_us"} for row in records]), flush=True)


if __name__ == "__main__":
    main()
