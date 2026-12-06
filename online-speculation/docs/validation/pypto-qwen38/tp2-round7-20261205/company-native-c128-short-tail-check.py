"""Isolate the native C128 GDN short tail with known starting state.

Run with --compile-only to check the pinned compiler without an NPU.
The device run alternates zero and NaN padding after 17–32 valid rows.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import pypto.language as pl
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from pypto.runtime.distributed_runner import _assemble_chip_callables
import torch

from model import delta_core_c128, make_gdn_prefill_constants


@pl.jit(auto_scope=False)
def target_device(
    conv: pl.Tensor[[32, 5120], pl.BF16],
    q: pl.Tensor[[32, 1024], pl.FP32],
    k: pl.Tensor[[32, 1024], pl.FP32],
    decay: pl.Tensor[[32, 32], pl.FP32],
    beta: pl.Tensor[[32, 32], pl.FP32],
    slots: pl.Tensor[[1], pl.INT32],
    states: pl.InOut[pl.Tensor[[32, 48, 24, 128, 128], pl.FP32]],
    out: pl.InOut[pl.Tensor[[32, 3072], pl.BF16]],
    length: pl.Scalar[pl.INT32],
):
    inclusive, strict, identity = make_gdn_prefill_constants(length)
    delta_core_c128(conv, q, k, decay, beta, states, out, 3, slots, 0, 1, 0,
                    pl.cast(length, pl.INDEX),
                    inclusive, strict, identity, 0)
    return states, out


@pl.jit.host
def target(
    conv: pl.Tensor, q: pl.Tensor, k: pl.Tensor, decay: pl.Tensor, beta: pl.Tensor,
    slots: pl.Tensor, states: pl.InOut[pl.Tensor], out: pl.InOut[pl.Tensor],
    length: pl.Scalar[pl.INT32],
):
    return target_device(conv, q, k, decay, beta, slots, states, out, length, device=0)


def teacher(conv, q, k, decay, beta, state, length):
    heads = torch.arange(24) // 3
    values = conv[:, 2048:].float().reshape(32, 24, 128)
    q = q.reshape(32, 8, 128)[:, heads, :]
    k = k.reshape(32, 8, 128)[:, heads, :]
    results = []
    for i in range(length):
        state = state * decay[i, :24].exp()[:, None, None]
        prediction = torch.einsum("hvk,hk->hv", state, k[i])
        delta = (values[i] - prediction) * beta[i, :24, None]
        state = state + delta.unsqueeze(-1) * k[i].unsqueeze(-2)
        results.append(torch.einsum("hvk,hk->hv", state, q[i]))
    return torch.stack(results).reshape(length, 3072).bfloat16(), state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--result", default="short-c128.json", type=Path)
    opts = parser.parse_args()
    fp32, bf16, ints = torch.float32, torch.bfloat16, torch.int32
    shapes = (
        ((32, 5120), bf16), ((32, 1024), fp32), ((32, 1024), fp32),
        ((32, 32), fp32), ((32, 32), fp32), ((1,), ints),
        ((32, 48, 24, 128, 128), fp32), ((32, 3072), bf16),
    )
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    program = target.compile(*(torch.empty(shape, device="meta", dtype=dtype)
                               for shape, dtype in shapes), 19, config=config)
    _assemble_chip_callables(program)
    print("SHORT_C128_COMPILED", program.output_dir, flush=True)
    if opts.compile_only:
        return

    torch.manual_seed(241)
    torch.set_num_threads(2)
    canonical = [
        (torch.randn(32, 5120) * 0.1).bfloat16(),
        torch.nn.functional.normalize(torch.randn(32, 8, 128), dim=-1).flatten(1) / 128**0.5,
        torch.nn.functional.normalize(torch.randn(32, 8, 128), dim=-1).flatten(1),
        -torch.rand(32, 32) * 0.4,
        torch.rand(32, 32).bfloat16().float(),
    ]
    uploads = [torch.empty_like(field).share_memory_() for field in canonical]
    initial = (torch.randn(24, 128, 128) * 0.03).share_memory_()
    got_state = torch.empty_like(initial).share_memory_()
    got_out = torch.empty((32, 3072), dtype=bf16).share_memory_()
    slots = torch.zeros(1, dtype=ints).share_memory_()
    inherited = [*uploads, initial, got_state, got_out, slots]
    state_offset = initial.nbytes * 3
    records = []
    with DistributedWorker([program], config=config, persistent=True,
                           inherited_host_tensors=inherited) as worker:
        tensors = [worker.alloc_tensor(shape, dtype) for shape, dtype in shapes]
        worker.copy_to(tensors[5].data_ptr, slots.data_ptr(), slots.nbytes)
        for length in (17, 18, 19, 31, 32):
            expected_out, expected_state = teacher(*canonical, initial, length)
            for trial in range(opts.trials):
                poison = trial % 2 == 1
                for dev, host, values in zip(tensors[:5], uploads, canonical, strict=True):
                    host.copy_(values)
                    host[length:].fill_(float("nan") if poison else 0)
                    worker.copy_to(dev.data_ptr, host.data_ptr(), host.nbytes)
                worker.copy_to(tensors[6].data_ptr, initial.data_ptr(), initial.nbytes,
                               dst_offset=state_offset)
                start = perf_counter()
                worker.run(program, *tensors, length, config=config)
                elapsed_ms = (perf_counter() - start) * 1000
                worker.copy_from(dst_host_ptr=got_state.data_ptr(), src_dev_ptr=tensors[6].data_ptr,
                                 nbytes=got_state.nbytes, src_offset=state_offset)
                worker.copy_from(dst_host_ptr=got_out.data_ptr(), src_dev_ptr=tensors[7].data_ptr,
                                 nbytes=got_out.nbytes)
                observed = got_out[:length]
                errors = {
                    "valid_rows": length, "poison_padding": poison, "elapsed_ms": elapsed_ms,
                    "nonfinite_output": int((~observed.isfinite()).sum()),
                    "nonfinite_state": int((~got_state.isfinite()).sum()),
                    "output_max_abs": float((observed.float() - expected_out.float()).abs().max()),
                    "state_max_abs": float((got_state - expected_state).abs().max()),
                    "output_sha256": sha256(observed.view(torch.uint8).numpy()).hexdigest(),
                    "state_sha256": sha256(got_state.view(torch.uint8).numpy()).hexdigest(),
                }
                records.append(errors)
                print(errors, flush=True)
                if errors["nonfinite_output"] or errors["nonfinite_state"]:
                    break
    for record in records:
        for label in ("output_max_abs", "state_max_abs"):
            if not record[label] < float("inf"):
                record[label] = None
    opts.result.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
