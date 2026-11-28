"""Measure the single-request TP2 draft projection with 16 versus 32 compute rows."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import time

import pypto
import pypto.language as pl
import torch
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from serving.model import linear_bf16_m16, linear_bf16_m32, linear_partial_m16, linear_partial_m32

from blockspec.pypto_qwen38.baseline import runtime_identity
from summarize_qwen38_pypto_profile import summarize


def entry(projection):
    @pl.jit
    def chip(x: pl.Tensor, weight: pl.Tensor, out: pl.Out[pl.Tensor]):
        return projection(x, weight, out)

    @pl.jit.host
    def host(x: pl.Tensor, weight: pl.Tensor, out: pl.Out[pl.Tensor]):
        chip(x, weight, out, device=0)

    return host


def measure(output):
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(782)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0], num_sub_workers=0))
    programs, inputs = {}, {}
    cases = (
        ("gdn_qkv", 5120, 5120, torch.bfloat16),
        ("full_q_with_gate", 5120, 6144, torch.bfloat16),
        ("attention_o", 3072, 5120, torch.float32),
    )
    widths = (32, 16)
    warmup, repeats, profile_repeats = 5, 24, 3
    for name, inner, columns, dtype in cases:
        x = torch.randn((32, inner), generator=generator, dtype=torch.bfloat16).mul_(.1)
        weight = torch.randn((columns, inner), generator=generator, dtype=torch.bfloat16).mul_(.05)
        inputs[name] = x, weight
        projections = (linear_bf16_m32, linear_bf16_m16) if dtype == torch.bfloat16 else (
            linear_partial_m32, linear_partial_m16)
        for rows, projection in zip(widths, projections, strict=True):
            programs[name, rows] = entry(projection).compile(
                x[:rows], weight, torch.empty((rows, columns), dtype=dtype), config=config)
    result = dict(scope="single NPU with TP2-local Qwen3.8 draft projections",
                  runtime=runtime_identity(pypto), device="Ascend A2 910B3", seed=782,
                  warmup=warmup, repeats=repeats, profile_repeats=profile_repeats, cases={})
    with DistributedWorker(list(programs.values()), config=config) as worker:
        for name, inner, columns, dtype in cases:
            x, weight = inputs[name]
            resident_weight = worker.alloc_tensor(weight.shape, weight.dtype, init=weight)
            resident_inputs = {r: worker.alloc_tensor((r, inner), x.dtype, init=x[:r]) for r in widths}
            resident_outputs = {r: worker.alloc_tensor((r, columns), dtype) for r in widths}

            def run(rows, run_config=config):
                start = time.perf_counter_ns()
                worker.run(programs[name, rows], resident_inputs[rows], resident_weight,
                           resident_outputs[rows], config=run_config)
                return (time.perf_counter_ns() - start) / 1000

            for rows in widths:
                for _ in range(warmup):
                    run(rows)
            samples = {r: [] for r in widths}
            for i in range(repeats):
                for rows in widths if i % 2 == 0 else widths[::-1]:
                    samples[rows].append(run(rows))
            values, windows = {}, {}
            reference = (x[:16].float() @ weight.float().T).to(dtype).float()
            for rows in widths:
                host = torch.empty((rows, columns), dtype=dtype)
                worker.copy_from(host.data_ptr(), resident_outputs[rows].data_ptr, host.nbytes)
                values[rows] = host[:16].float()
                torch.testing.assert_close(values[rows], reference, rtol=.02, atol=.002)
                windows[rows] = []
                for _ in range(profile_repeats):
                    run(rows, replace(config, enable_chip_swimlane=1))
                    traces = Path(programs[name, rows].output_dir).rglob("merged_swimlane*.json")
                    path = max(traces, key=lambda p: p.stat().st_mtime_ns)
                    windows[rows].append(summarize(json.loads(path.read_text()))["device_task_window_us"])
            returned = torch.empty_like(weight)
            worker.copy_from(returned.data_ptr(), resident_weight.data_ptr, returned.nbytes)
            assert torch.equal(weight, returned)
            result["cases"][name] = {
                "input_channels": inner, "output_channels": columns, "compute_rows": widths,
                "precision_checked_rows": 16, "input_dtype": str(x.dtype), "output_dtype": str(dtype),
                "pair_max_abs": float((values[16] - values[32]).abs().max()),
                "torch_max_abs": {r: float((v - reference).abs().max()) for r, v in values.items()},
                "weights_bitwise_unchanged": True,
                "resident_median_us": {r: statistics.median(t) for r, t in samples.items()},
                "resident_samples_us": samples,
                "device_window_median_us": {r: statistics.median(t) for r, t in windows.items()},
                "device_window_samples_us": windows,
            }
            for handle in [resident_weight, *resident_inputs.values(), *resident_outputs.values()]:
                worker.free_tensor(handle)
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    measure(parser.parse_args().output)
