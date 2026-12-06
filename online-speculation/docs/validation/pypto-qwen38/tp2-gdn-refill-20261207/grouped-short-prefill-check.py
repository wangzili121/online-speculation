"""Compare independent packed GDN prefills with identical recurrent inputs."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from serving.model import (delta_normalize_prefill_tail, delta_normalize_short_prefills,
                   delta_serial_prefill_tail, delta_serial_short_prefills)
import pypto.language as pl
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from pypto.runtime.distributed_runner import _assemble_chip_callables
import torch


@pl.jit(auto_scope=False)
def device(
    conv: pl.Tensor[[2048, 5120], pl.BF16], q: pl.Tensor[[2048, 1024], pl.FP32],
    k: pl.Tensor[[2048, 1024], pl.FP32], decay: pl.Tensor[[2048, 32], pl.FP32],
    beta: pl.Tensor[[2048, 32], pl.FP32], counts: pl.Tensor[[32], pl.INT32],
    offsets: pl.Tensor[[32], pl.INT32], slots: pl.Tensor[[32], pl.INT32],
    states: pl.InOut[pl.Tensor[[32, 48, 24, 128, 128], pl.FP32]],
    out: pl.InOut[pl.Tensor[[2048, 3072], pl.BF16]], grouped: pl.Scalar[pl.INT32],
):
    if grouped == 1:
        delta_normalize_short_prefills(conv, q, k, counts, offsets)
        delta_serial_short_prefills(conv, q, k, decay, beta, counts, offsets, slots, states, out, 3)
    else:
        for index in pl.range(32):
            count = pl.cast(pl.read(counts, [index]), pl.INDEX)
            if count > 16:
                if count < 64:
                    row = pl.cast(pl.read(offsets, [index]), pl.INDEX)
                    slot = pl.cast(pl.read(slots, [index]), pl.INDEX)
                    delta_normalize_prefill_tail(conv, q, k, row, count)
                    delta_serial_prefill_tail(conv, q, k, decay, beta, states, out, 3, slot, row, count)
    return states, out


@pl.jit.host
def target(
    conv: pl.Tensor, q: pl.Tensor, k: pl.Tensor, decay: pl.Tensor, beta: pl.Tensor,
    counts: pl.Tensor, offsets: pl.Tensor, slots: pl.Tensor, states: pl.InOut[pl.Tensor],
    out: pl.InOut[pl.Tensor], grouped: pl.Scalar[pl.INT32],
):
    return device(conv, q, k, decay, beta, counts, offsets, slots, states, out, grouped, device=0)


def copy_to(worker, tensor, host, *, offset=0):
    worker.copy_to(tensor.data_ptr, host.data_ptr(), host.nbytes, dst_offset=offset)


def copy_from(worker, tensor, host, *, offset=0):
    worker.copy_from(dst_host_ptr=host.data_ptr(), src_dev_ptr=tensor.data_ptr,
                     nbytes=host.nbytes, src_offset=offset)


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--result", default="grouped.json", type=Path)
    opts = parser.parse_args()
    bf16, fp32, i32 = torch.bfloat16, torch.float32, torch.int32
    specs = (
        ((2048, 5120), bf16), ((2048, 1024), fp32), ((2048, 1024), fp32),
        ((2048, 32), fp32), ((2048, 32), fp32), ((32,), i32), ((32,), i32), ((32,), i32),
        ((32, 48, 24, 128, 128), fp32), ((2048, 3072), bf16),
    )
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    program = target.compile(*(torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in specs),
                             0, config=config)
    _assemble_chip_callables(program)
    print("GDN_GROUPED_COMPILED", flush=True)
    if opts.compile_only:
        return

    torch.manual_seed(813)
    torch.set_num_threads(2)
    conv = ((torch.randn(2048, 5120) * 0.1).to(bf16)).share_memory_()
    q = torch.full((2048, 1024), float("nan")).share_memory_()
    k = q.clone().share_memory_()
    decay = (-torch.rand(2048, 32) * 0.4).share_memory_()
    beta = torch.rand(2048, 32).bfloat16().float().share_memory_()
    offsets = (torch.arange(32, dtype=i32) * 64).share_memory_()
    slots = torch.randperm(32, dtype=i32).share_memory_()
    counts = torch.zeros(32, dtype=i32).share_memory_()
    initial = [(torch.randn(24, 128, 128) * 0.03).share_memory_() for _ in range(32)]
    output = torch.empty((2048, 3072), dtype=bf16).share_memory_()
    state = torch.empty_like(initial[0]).share_memory_()
    reports = []
    with DistributedWorker([program], config=config, persistent=True,
                           inherited_host_tensors=[conv, q, k, decay, beta, counts, offsets,
                                                   slots, output, state, *initial]) as worker:
        tensors = [worker.alloc_tensor(shape, dtype) for shape, dtype in specs]
        for position, host in ((1, q), (2, k), (3, decay), (4, beta), (6, offsets), (7, slots)):
            copy_to(worker, tensors[position], host)
        for live in (1, 2, 4, 8, 16, 32):
            counts.zero_()
            pattern = (17, 31, 32, 33, 48, 63, 19, 62)
            lengths = [pattern[i % len(pattern)] for i in range(live)]
            counts[:live] = torch.as_tensor(lengths, dtype=i32)
            copy_to(worker, tensors[5], counts)
            payload = conv.clone()
            valid = []
            for index, start in enumerate(offsets.tolist()):
                count = int(counts[index])
                payload[start + count:start + 64].fill_(float("nan"))
                valid.extend(range(start, start + count))
            original = conv.clone()
            conv.copy_(payload)
            copy_to(worker, tensors[0], conv)
            conv.copy_(original)
            times = {0: [], 1: []}
            references = {}
            for trial, grouped in enumerate((0, 1, 1, 0, 0, 1)):
                for index, slot in enumerate(slots[:live].tolist()):
                    copy_to(worker, tensors[8], initial[index], offset=(slot * 48 + 3) * state.nbytes)
                start = perf_counter()
                worker.run(program, *tensors, grouped, config=config)
                times[grouped].append((perf_counter() - start) * 1000)
                if trial < 2:
                    copy_from(worker, tensors[9], output)
                    live_rows = output[valid]
                    assert torch.isfinite(live_rows).all()
                    state_hashes = []
                    for slot in slots[:live].tolist():
                        copy_from(worker, tensors[8], state, offset=(slot * 48 + 3) * state.nbytes)
                        assert torch.isfinite(state).all()
                        state_hashes.append(digest(state))
                    references[grouped] = [digest(live_rows), *state_hashes]
            assert references[0] == references[1], (live, references)
            record = dict(requests=live, tokens=sum(lengths), lengths=lengths, exact=True,
                          separate_ms=median(times[0]), grouped_ms=median(times[1]),
                          samples_ms=times)
            reports.append(record)
            print(record, flush=True)
    opts.result.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
