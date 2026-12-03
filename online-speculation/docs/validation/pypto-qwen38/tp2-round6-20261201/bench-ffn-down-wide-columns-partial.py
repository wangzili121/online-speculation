"""Measure partially filled M16 FFN down from the same real TP2 weight banks."""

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

from serving.orthrus.kernels.projection import orthrus_m16_partial_down


ROWS, HIDDEN, INNER = 16, 5120, 8704
BANKS = 24
LABELS = ("baseline", "n256k256")
ACTIVE = (1, 4, 6, 8, 12, 14, 16)


def make_probe(label):
    baseline = label == "baseline"

    @pl.jit.inline(auto_scope=False)
    def explicit(x: pl.Tensor, w: pl.Tensor, y: pl.Tensor, active: pl.Scalar[pl.INDEX]):
        for worker in pl.spmd(20, name_hint="orthrus_down_m16_fixpipe"):
            pl.set_cache_policy(w, pl.CachePolicy.BYPASS)
            for panel in pl.range(worker, HIDDEN // 256, 20):
                col = panel * 256
                acc = pl.tile.create([ROWS, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
                for k in pl.pipeline(0, INNER // 256, stage=2):
                    a = pl.tile.load(x, [0, k * 256], [ROWS, 256], valid_shape=[active, 256],
                                     target_memory=pl.MemorySpace.Mat)
                    b = pl.tile.load(w, [col, k * 256], [256, 256], target_memory=pl.MemorySpace.Mat)
                    acc = pl.tile.matmul_acc(acc, a, pl.tile.transpose_view(b), init_cond=k == 0)
                pl.tile.store(pl.tile.set_validshape(acc, active, 256), [0, col], y)
        return y

    @pl.jit(auto_scope=False)
    def projection(x: pl.Tensor[[BANKS * ROWS, INNER], pl.BF16],
                   w: pl.Tensor[[BANKS * HIDDEN, INNER], pl.BF16],
                   out: pl.InOut[pl.Tensor[[BANKS * ROWS, HIDDEN], pl.FP32]], active: pl.Scalar[pl.INDEX]):
        for bank in pl.range(BANKS):
            with pl.scope():
                a = pl.slice(x, [ROWS, INNER], [bank * ROWS, 0])
                b = pl.slice(w, [HIDDEN, INNER], [bank * HIDDEN, 0])
                y = pl.slice(out, [ROWS, HIDDEN], [bank * ROWS, 0])
                if baseline:
                    orthrus_m16_partial_down(a, b, y, active)
                else:
                    explicit(a, b, y, active)
        return out

    @pl.jit.host
    def entry(x: pl.Tensor, w: pl.Tensor, out: pl.InOut[pl.Tensor], active: pl.Scalar[pl.INDEX]):
        return projection(x, w, out, active, device=0)

    return entry


def main():
    torch.set_num_threads(4)
    torch.manual_seed(67)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    layout = ((BANKS * ROWS, INNER), (BANKS * HIDDEN, INNER), (BANKS * ROWS, HIDDEN))
    types = (torch.bfloat16, torch.bfloat16, torch.float32)
    spec = [torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in zip(layout, types, strict=True)]
    programs = [make_probe(label).compile(*spec, ROWS, config=config) for label in LABELS]
    for program in programs:
        _assemble_chip_callables(program)
    if os.environ["COMPILE_ONLY"] == "1":
        print("M16 partial projection variants compiled", flush=True)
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
    untouched = torch.full(layout[2], -731.0, dtype=torch.float32)
    report = dict(complete=True, physical_card=card, rows=ROWS, n=HIDDEN, k=INNER, banks=BANKS,
                  weights=keys, tile={"baseline": [128, 512], "n256k256": [256, 256]}, weight_bytes=weights.nbytes, model_index_sha256=sha256(index).hexdigest(), cases={})
    with DistributedWorker(programs, config=config, persistent=True, inherited_host_tensors=[host]) as worker:
        dx, dw = [worker.alloc_tensor(t.shape, t.dtype, init=t) for t in (x, weights)]
        dest = worker.alloc_tensor(host.shape, host.dtype)
        for active in ACTIVE:
            value = untouched.view(BANKS, ROWS, HIDDEN)
            outputs = []
            for program in programs:
                worker.copy_to(dest.data_ptr, untouched.data_ptr(), untouched.nbytes)
                worker.run(program, dx, dw, dest, active, config=config)
                worker.copy_from(host.data_ptr(), dest.data_ptr, host.nbytes)
                rows = host.view(BANKS, ROWS, HIDDEN)
                assert torch.isfinite(rows).all() and torch.count_nonzero(rows[:, :active])
                outputs.append((rows[:, :active].clone(), torch.equal(rows[:, active:], value[:, active:])))
            times = [[] for _ in programs]
            for repeat in range(12):
                order = range(len(programs)) if repeat % 2 == 0 else reversed(range(len(programs)))
                for arm in order:
                    started = perf_counter_ns()
                    worker.run(programs[arm], dx, dw, dest, active, config=config)
                    if repeat >= 2:
                        times[arm].append((perf_counter_ns() - started) / 1e6)
            cases = {}
            for label, (rows, tail_untouched), timings in zip(LABELS, outputs, times, strict=True):
                baseline = outputs[0][0]
                cases[label] = dict(fp32_exact=torch.equal(baseline.view(torch.int32), rows.view(torch.int32)),
                                    bf16_exact=torch.equal(baseline.bfloat16(), rows.bfloat16()),
                                    max_abs=float((baseline-rows).abs().max()), tail_untouched=tail_untouched,
                                    median_ms=median(timings), raw_ms=timings)
                print(active, label, cases[label]["fp32_exact"], tail_untouched, cases[label]["median_ms"], flush=True)
            report["cases"][active] = cases
    Path("wide-columns-partial.json").write_text(json.dumps(report, indent=2)+"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
