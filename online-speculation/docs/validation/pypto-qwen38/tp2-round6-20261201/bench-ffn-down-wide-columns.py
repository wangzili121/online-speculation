"""Measure the full-row verifier FFN down projection against equal-precision alternatives."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from statistics import median
from time import perf_counter_ns

import pypto.language as pl
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from pypto.runtime.distributed_runner import _assemble_chip_callables
from safetensors import safe_open
import torch

from serving.orthrus.kernels.projection import orthrus_m16_row_projection


ROWS, HIDDEN, INNER = 16, 5120, 8704
BANKS = 24
MODES = {"baseline": (128, 512, True), "ld256": (128, 256, True),
         "n256k256": (256, 256, True), "n256k512": (256, 512, False)}


def make_probe(label):
    columns, depth, prefetch = MODES[label]
    baseline = label == 'baseline'

    @pl.jit.inline(auto_scope=False)
    def explicit(x: pl.Tensor, w: pl.Tensor, y: pl.Tensor):
        for worker in pl.spmd(20, name_hint="orthrus_down_tile"):
            pl.set_cache_policy(w, pl.CachePolicy.BYPASS)
            for panel in pl.range(worker, HIDDEN // columns, 20):
                col = panel * columns
                acc = pl.tile.create([ROWS, columns], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
                if prefetch:
                    for k in pl.pipeline(0, INNER // depth, stage=2):
                        a = pl.tile.load(x, [0, k * depth], [ROWS, depth], target_memory=pl.MemorySpace.Mat)
                        b = pl.tile.load(w, [col, k * depth], [columns, depth], target_memory=pl.MemorySpace.Mat)
                        acc = pl.tile.matmul_acc(acc, a, pl.tile.transpose_view(b), init_cond=k == 0)
                else:
                    for k in pl.range(INNER // depth):
                        a = pl.tile.load(x, [0, k * depth], [ROWS, depth], target_memory=pl.MemorySpace.Mat)
                        b = pl.tile.load(w, [col, k * depth], [columns, depth], target_memory=pl.MemorySpace.Mat)
                        acc = pl.tile.matmul_acc(acc, a, pl.tile.transpose_view(b), init_cond=k == 0)
                pl.tile.store(acc, [0, col], y)
        return y

    @pl.jit(auto_scope=False)
    def projection(x: pl.Tensor[[BANKS * ROWS, INNER], pl.BF16],
                   w: pl.Tensor[[BANKS * HIDDEN, INNER], pl.BF16],
                   out: pl.Out[pl.Tensor[[BANKS * ROWS, HIDDEN], pl.FP32]]):
        for bank in pl.range(BANKS):
            with pl.scope():
                a = pl.slice(x, [ROWS, INNER], [bank * ROWS, 0])
                b = pl.slice(w, [HIDDEN, INNER], [bank * HIDDEN, 0])
                y = pl.slice(out, [ROWS, HIDDEN], [bank * ROWS, 0])
                if baseline:
                    orthrus_m16_row_projection(a, b, y, 17)
                else:
                    explicit(a, b, y)
        return out

    @pl.jit.host
    def entry(x: pl.Tensor, w: pl.Tensor, out: pl.Out[pl.Tensor]):
        return projection(x, w, out, device=0)

    return entry


def main():
    torch.set_num_threads(4)
    torch.manual_seed(67)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    layout = ((BANKS * ROWS, INNER), (BANKS * HIDDEN, INNER), (BANKS * ROWS, HIDDEN))
    types = (torch.bfloat16, torch.bfloat16, torch.float32)
    spec = [torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in zip(layout, types, strict=True)]
    binaries, errors = {}, {}
    for label in MODES:
        try:
            program = make_probe(label).compile(*spec, config=config)
            _assemble_chip_callables(program)
        except Exception as exc:
            if label == "baseline":
                raise
            errors[label] = str(exc)[-1200:]
        else:
            binaries[label] = program
    labels, programs = list(binaries), list(binaries.values())
    print("compiled", labels, "errors", errors, flush=True)
    if os.environ["COMPILE_ONLY"] == "1":
        return 0

    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    inventory = subprocess.check_output(["/usr/local/sbin/npu-smi", "info"], text=True)
    if f"No running processes found in NPU {card}" not in inventory:
        return 75
    checkpoint = Path(os.environ["WEIGHT_FIXTURE_ROOT"])
    index = (checkpoint / "model.safetensors.index.json").read_bytes()
    locations = json.loads(index)["weight_map"]
    x = torch.randn(layout[0], dtype=torch.bfloat16)
    weights = torch.empty(layout[1], dtype=torch.bfloat16)
    keys = [f"model.language_model.layers.{layer}.mlp.down_proj.weight" for layer in range(BANKS)]
    for bank, key in enumerate(keys):
        with safe_open(str(checkpoint / locations[key]), framework="pt", device="cpu") as shard:
            weights[bank * HIDDEN:(bank + 1) * HIDDEN].copy_(shard.get_slice(key)[:, :INNER])
    host = torch.empty(layout[2], dtype=torch.float32).share_memory_()
    with DistributedWorker(programs, config=config, persistent=True, inherited_host_tensors=[host]) as worker:
        dx, dw = [worker.alloc_tensor(t.shape, t.dtype, init=t) for t in (x, weights)]
        dest = worker.alloc_tensor(host.shape, host.dtype)
        outputs = []
        for program in programs:
            worker.run(program, dx, dw, dest, config=config)
            worker.copy_from(host.data_ptr(), dest.data_ptr, host.nbytes)
            assert torch.isfinite(host).all() and torch.count_nonzero(host)
            outputs.append(host.clone())
        times = [[] for _ in programs]
        for repeat in range(16):
            order = range(len(programs)) if repeat % 2 == 0 else reversed(range(len(programs)))
            for arm in order:
                started = perf_counter_ns()
                worker.run(programs[arm], dx, dw, dest, config=config)
                if repeat >= 2:
                    times[arm].append((perf_counter_ns() - started) / 1e6)

    report = dict(complete=True, physical_card=card, rows=ROWS, n=HIDDEN, k=INNER, banks=BANKS, weights=keys, modes=MODES, compile_errors=errors,
                  weight_bytes=weights.nbytes, model_index_sha256=sha256(index).hexdigest(), cases={})
    for label, value, timings in zip(labels, outputs, times, strict=True):
        baseline = outputs[0]
        report["cases"][label] = dict(fp32_exact=torch.equal(baseline, value),
                                      bf16_exact=torch.equal(baseline.bfloat16(), value.bfloat16()),
                                      max_abs=float((baseline - value).abs().max()),
                                      median_ms=median(timings), raw_ms=timings)
    Path("wide-down.json").write_text(json.dumps(report, indent=2) + "\n")
    for label, case in report["cases"].items():
        print(label, case["fp32_exact"], case["median_ms"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
