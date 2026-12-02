"""Check exact GDN backward state reuse on production last-4 shapes."""

import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from time import perf_counter_ns

import torch
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from pypto.runtime.distributed_runner import _assemble_chip_callables

from training_gdn_baseline import make_recurrence, make_recurrence_reduce, make_recurrence_vjp
from training_gdn_programs import make_recurrence_vjp as make_reusing_vjp
from training_gdn_reference import GDNShape


def allocate(worker, tensor, *, copy=False):
    return worker.alloc_tensor(tuple(tensor.shape), tensor.dtype, init=tensor if copy else None)


def read(worker, value):
    result = torch.empty(tuple(value.shape), dtype=value.dtype)
    worker.copy_from(result.data_ptr(), value.data_ptr, result.nbytes)
    return result


def variants(shape, config):
    h, d, t = shape.heads, shape.dimension, shape.rows
    count = t * h * (d // 16)

    def meta(*dims, dtype=torch.float32):
        return torch.empty(dims, device="meta", dtype=dtype)

    packed, decay, beta = meta(t, shape.channels, dtype=torch.bfloat16), meta(t, 64), meta(t, 64)
    input_state = meta(h * d, d)
    core = meta(t, h * d, dtype=torch.bfloat16)
    saved = meta((t + 1) * h * d, d)
    partials = (meta(count, d), meta(count, d), core, meta(count, 8), meta(count, 8))
    outputs = (packed, decay, beta)
    compiled = {
        "forward": make_recurrence(shape).compile(packed, decay, beta, input_state, core, saved, t, config=config),
        "base": make_recurrence_vjp(shape).compile(packed, decay, beta, saved, core, *partials, t, config=config),
        "carry": make_reusing_vjp(shape).compile(
            packed, decay, beta, saved, core, *partials, t, config=config),
        "reduce": make_recurrence_reduce(shape).compile(packed, *partials, *outputs, t, config=config),
    }
    return compiled


def evaluate(worker, programs, shape, config):
    h, d, t = shape.heads, shape.dimension, shape.rows
    count = t * h * (d // 16)
    rng = torch.Generator().manual_seed(58341 + t)
    rand = lambda *dims: torch.randn(dims, generator=rng)
    packed = rand(t, shape.channels).mul_(0.25).bfloat16()
    decay = rand(t, 64).abs_().mul_(-.15)
    beta = rand(t, 64).sigmoid_()
    initial = rand(h * d, d).mul_(.03)
    upstream = rand(t, h * d).mul_(.125).bfloat16()
    source = [allocate(worker, value, copy=True) for value in (packed, decay, beta, initial, upstream)]
    core = allocate(worker, upstream)
    saved = worker.alloc_tensor(((t + 1) * h * d, d), torch.float32)
    partials = [worker.alloc_tensor(dims, dtype) for dims, dtype in (
        ((count, d), torch.float32), ((count, d), torch.float32), ((t, h * d), torch.bfloat16),
        ((count, 8), torch.float32), ((count, 8), torch.float32))]
    finals = [allocate(worker, value) for value in (packed, decay, beta)]
    report = []
    try:
        for width in sorted({1, 4, 8, 16, t - 1, t}):
            worker.run(programs["forward"], *source[:4], core, saved, width, config=config)
            before = read(worker, saved)

            def run(name):
                started = perf_counter_ns()
                worker.run(programs[name], *source[:3], saved, source[4], *partials, width, config=config)
                return (perf_counter_ns() - started) / 1e6

            def capture(name):
                run(name)
                worker.run(programs["reduce"], source[0], *partials, *finals, width, config=config)
                return [read(worker, value) for value in [*partials, *finals]]

            reference = capture("base")
            replay = capture("carry")
            assert any(bool(torch.count_nonzero(value)) for value in reference), (t, width)
            for lhs, rhs in zip(reference, replay, strict=True):
                assert torch.isfinite(lhs).all()
                assert lhs.view(torch.uint8).equal(rhs.view(torch.uint8)), (t, width, lhs.shape)
            assert before.view(torch.uint8).equal(read(worker, saved).view(torch.uint8)), (t, width, "tape")
            times = {"base": [], "carry": []}
            for trial in range(8):
                for name in (("base", "carry") if trial % 2 == 0 else ("carry", "base")):
                    times[name].append(run(name))
            row = dict(physical_rows=t, logical_width=width, query_heads=shape.query_heads, value_heads=h,
                       head_dim=d, value_tile=16, verified_elements=sum(v.numel() for v in reference),
                       medians_ms={name: median(samples) for name, samples in times.items()}, samples_ms=times)
            report.append(row)
            print(row["physical_rows"], row["logical_width"], row["medians_ms"], flush=True)
    finally:
        for value in [*source, core, saved, *partials, *finals]:
            worker.free_tensor(value)
    return report


def main():
    cfg = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0], num_sub_workers=0))
    shapes = [GDNShape(rows=t) for t in (16, 32)]
    programs = {s.rows: variants(s, cfg) for s in shapes}
    if os.environ.get("COMPILE_ONLY") == "1":
        for stage in programs.values():
            for program in stage.values():
                _assemble_chip_callables(program)
        print("Compiled", sum(map(len, programs.values())), flush=True)
        return 0
    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    inventory = subprocess.check_output(["/usr/local/sbin/npu-smi", "info"], text=True)
    if card not in re.findall(r"No running processes found in NPU (\d+)", inventory):
        return 75
    with DistributedWorker([p for stages in programs.values() for p in stages.values()],
                           config=cfg, persistent=True) as worker:
        cases = [row for shape in shapes for row in evaluate(worker, programs[shape.rows], shape, cfg)]
    report = dict(complete=True, physical_card=card, precision="FP32 saved state with BF16 activations", cases=cases)
    Path("results.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
