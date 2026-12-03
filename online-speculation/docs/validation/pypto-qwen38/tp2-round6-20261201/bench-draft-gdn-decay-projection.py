"""Compare GDN decay and beta preparation with the fixed draft rounding order."""

import json
import os
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter_ns

import pypto.language as pl
from safetensors import safe_open
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from pypto.runtime.distributed_runner import _assemble_chip_callables
import torch

from serving.model import delta_ab_decode, linear_bf16_m16

LAYERS = 48
ROWS = 16
HIDDEN = 5120


def build(mode):
    @pl.jit.inline
    def finish(a: pl.Tensor, b: pl.Tensor, al: pl.Tensor, dt: pl.Tensor,
               decay: pl.Tensor, beta: pl.Tensor):
        for block in pl.spmd(1, name_hint="draft_decay_beta"):
            row = block * 16
            av = pl.cast(pl.slice(a, [16, 32], [row, 0]), pl.FP32)
            bv = pl.cast(pl.slice(b, [16, 32], [row, 0]), pl.FP32)
            bias = pl.cast(dt, pl.FP32)
            shifted = pl.col_expand_add(av, bias)
            softplus = pl.add(pl.maximum(shifted, 0.), pl.log(pl.add(pl.exp(pl.neg(pl.abs(shifted))), 1.)))
            decay[row:row + 16, 0:32] = pl.neg(pl.col_expand_mul(softplus, pl.exp(al)))
            sigmoid = pl.div(pl.full([16, 32], pl.FP32, value=1.), pl.add(pl.exp(pl.neg(bv)), 1.),
                             high_precision=True)
            beta[row:row + 16, 0:32] = pl.cast(pl.cast(sigmoid, pl.BF16, mode="rint"), pl.FP32)

    @pl.jit.inline
    def fused(x: pl.Tensor, aw: pl.Tensor, bw: pl.Tensor, al: pl.Tensor, dt: pl.Tensor,
              decay: pl.Tensor, beta: pl.Tensor):
        for block in pl.spmd(1, name_hint="draft_project_decay_beta"):
            row = block * 16
            aa = pl.tile.create([16, 32], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            bb = pl.tile.create([16, 32], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            for panel in pl.pipeline(0, 10, stage=2):
                h = pl.tile.load(x, [row, panel * 512], [16, 512], target_memory=pl.MemorySpace.Mat)
                wa = pl.tile.load(aw, [0, panel * 512], [32, 512], target_memory=pl.MemorySpace.Mat)
                wb = pl.tile.load(bw, [0, panel * 512], [32, 512], target_memory=pl.MemorySpace.Mat)
                aa = pl.tile.matmul_acc(aa, h, pl.tile.transpose_view(wa), init_cond=panel == 0)
                bb = pl.tile.matmul_acc(bb, h, pl.tile.transpose_view(wb), init_cond=panel == 0)
            for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                av = pl.tile.cast(pl.tile.cast(pl.aiv_shard(aa), pl.BF16, mode="rint"), pl.FP32)
                bv = pl.tile.cast(pl.tile.cast(pl.aiv_shard(bb), pl.BF16, mode="rint"), pl.FP32)
                bias = pl.cast(pl.load(dt, [0, 0], [1, 32]), pl.FP32)
                alpha = pl.load(al, [0, 0], [1, 32])
                shifted = pl.col_expand_add(av, bias)
                softplus = pl.add(pl.maximum(shifted, 0.), pl.log(pl.add(pl.exp(pl.neg(pl.abs(shifted))), 1.)))
                pl.tile.store(pl.neg(pl.col_expand_mul(softplus, pl.exp(alpha))), [row + lane * 8, 0], decay)
                sigmoid = pl.div(pl.tile.full([8, 32], pl.FP32, value=1.),
                                 pl.add(pl.exp(pl.neg(bv)), 1.), high_precision=True)
                pl.tile.store(pl.cast(pl.cast(sigmoid, pl.BF16, mode="rint"), pl.FP32), [row + lane * 8, 0], beta)

    @pl.jit(auto_scope=False)
    def chip(x: pl.Tensor, wa: pl.Tensor, wb: pl.Tensor, al: pl.Tensor, dt: pl.Tensor,
             decay: pl.Out[pl.Tensor], beta: pl.Out[pl.Tensor]):
        for i in pl.range(LAYERS):
            with pl.scope():
                xn = pl.slice(x, [ROWS, HIDDEN], [i * ROWS, 0])
                aw = pl.slice(wa, [128, HIDDEN], [i * 128, 0])
                bw = pl.slice(wb, [128, HIDDEN], [i * 128, 0])
                alpha = pl.slice(al, [1, 32], [i, 0])
                bias = pl.slice(dt, [1, 32], [i, 0])
                g = pl.slice(decay, [ROWS, 32], [i * ROWS, 0])
                b = pl.slice(beta, [ROWS, 32], [i * ROWS, 0])
                if mode == 2:
                    fused(xn, aw, bw, alpha, bias, g, b)
                else:
                    ap = pl.create_tensor([ROWS, 128], dtype=pl.BF16)
                    bp = pl.create_tensor([ROWS, 128], dtype=pl.BF16)
                    if mode == 0:
                        linear_bf16_m16(xn, aw, ap, True)
                        linear_bf16_m16(xn, bw, bp, True)
                    else:
                        delta_ab_decode(xn, aw, bw, ap, bp)
                    finish(ap, bp, alpha, bias, g, b)
        return decay, beta

    @pl.jit.host
    def entry(x: pl.Tensor, a: pl.Tensor, b: pl.Tensor, al: pl.Tensor, dt: pl.Tensor,
              decay: pl.Out[pl.Tensor], beta: pl.Out[pl.Tensor]):
        return chip(x, a, b, al, dt, decay, beta, device=0)

    return entry


def read_fixture():
    root = Path(os.environ["WEIGHT_FIXTURE_ROOT"])
    mapping = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    layers = range(64)

    def load(layer, suffix):
        key = f"model.language_model.layers.{layer}.linear_attn.{suffix}"
        with safe_open(str(root / mapping[key]), framework="pt", device="cpu") as reader:
            return reader.get_slice(key)[:24]

    inputs = [torch.randn((LAYERS * ROWS, HIDDEN), dtype=torch.bfloat16)]
    for suffix, columns, dtype in (("in_proj_a.weight", 128, torch.bfloat16),
                                   ("in_proj_b.weight", 128, torch.bfloat16),
                                   ("A_log", 32, torch.float32), ("dt_bias", 32, torch.bfloat16)):
        blocks = []
        for layer in layers:
            if layer % 4 != 3:
                tensor = load(layer, suffix).to(dtype)
                block = torch.zeros((columns, *tensor.shape[1:]), dtype=dtype)
                block[:24] = tensor
                blocks.append(block)
        inputs.append(torch.cat(blocks) if columns == 128 else torch.stack(blocks))
    return inputs


def main():
    torch.manual_seed(31)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    weight = ((LAYERS * 128, HIDDEN), torch.bfloat16)
    output = ((LAYERS * ROWS, 32), torch.float32)
    specs = [((LAYERS * ROWS, HIDDEN), torch.bfloat16), weight, weight,
             ((LAYERS, 32), torch.float32), ((LAYERS, 32), torch.bfloat16), output, output]
    meta = [torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in specs]
    programs = {}
    errors = {}
    for mode, name in enumerate(("baseline", "base_model_ab_decode", "fused_decay_beta")):
        try:
            program = build(mode).compile(*meta, config=config)
            _assemble_chip_callables(program)
            programs[name] = program
        except Exception as error:
            if mode == 0:
                raise
            errors[name] = str(error)[-1200:]
    if os.environ["COMPILE_ONLY"] == "1":
        print("compiled", list(programs), "errors", errors, flush=True)
        return
    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    inventory = subprocess.check_output(["/usr/local/sbin/npu-smi", "info"], text=True)
    if f"No running processes found in NPU {card}" not in inventory:
        return 75
    source = read_fixture()
    output = [torch.empty(LAYERS * ROWS, 32, dtype=torch.float32).share_memory_() for _ in range(2)]
    results = {}
    times = {name: [] for name in programs}
    with DistributedWorker(list(programs.values()), config=config, persistent=True,
                           inherited_host_tensors=output) as worker:
        inputs = [worker.alloc_tensor(x.shape, x.dtype, init=x) for x in source]
        buffers = [worker.alloc_tensor(x.shape, x.dtype) for x in output]
        for name, program in programs.items():
            worker.run(program, *inputs, *buffers, config=config)
            for host, device in zip(output, buffers, strict=True):
                worker.copy_from(host.data_ptr(), device.data_ptr, host.nbytes)
            assert all(torch.isfinite(x).all() and torch.count_nonzero(x) for x in output)
            results[name] = [x.clone() for x in output]
        order = list(programs)
        for i in range(20):
            cycle = i % len(order)
            for name in order[cycle:] + order[:cycle]:
                start = perf_counter_ns()
                worker.run(programs[name], *inputs, *buffers, config=config)
                if i > 1:
                    times[name].append((perf_counter_ns() - start) * 1e-6)
    baseline = results["baseline"]
    cases = {}
    for name, values in results.items():
        cases[name] = dict(median_ms=median(times[name]), raw_ms=times[name],
                           fp32_exact=[torch.equal(x, y) for x, y in zip(baseline, values, strict=True)],
                           max_abs=[float((x-y).abs().max()) for x, y in zip(baseline, values, strict=True)])
        print(name, cases[name]["fp32_exact"], cases[name]["median_ms"], flush=True)
    Path("gdn-decay-projection.json").write_text(json.dumps(
        dict(complete=True, layers=LAYERS, rows=ROWS, rank=0, hidden=HIDDEN, heads=24,
             projection_columns=32, physical_card=card, errors=errors, cases=cases), indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
