"""Compare native mixed GDN QKV/Z projections with paired row tiles."""

from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import monotonic_ns

import pypto.language as pl
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from pypto.runtime.distributed_runner import _assemble_chip_callables
from serving.model import (
    linear_bf16_bands,
    linear_bf16_m16_tail,
    linear_projection_pair_m128,
)
from serving.weight import TextWeights
import torch


H = 5120
WIDTHS = (272, 528, 784)
MODES = ("reference", "paired256")


def program(rows, panel_k):
    paired = panel_k != 0
    tile_k = panel_k if paired else 256

    @pl.jit(auto_scope=False)
    def chip(x: pl.Tensor[[rows, H], pl.BF16],
             qw: pl.Tensor[[H, H], pl.BF16], zw: pl.Tensor[[3072, H], pl.BF16],
             q: pl.Out[pl.Tensor[[rows, H], pl.BF16]],
             z: pl.Out[pl.Tensor[[rows, 3072], pl.BF16]]):
        if paired:
            linear_projection_pair_m128(x, qw, q, use_row_bands=True, panel_k=tile_k)
            linear_bf16_m16_tail(x, qw, q)
            linear_projection_pair_m128(x, zw, z, use_row_bands=True, panel_k=tile_k)
            linear_bf16_m16_tail(x, zw, z)
        else:
            linear_bf16_bands(x, qw, q)
            linear_bf16_bands(x, zw, z)

    @pl.jit.host
    def host(x: pl.Tensor[[rows, H], pl.BF16],
             qw: pl.Tensor[[H, H], pl.BF16], zw: pl.Tensor[[3072, H], pl.BF16],
             q: pl.Out[pl.Tensor[[rows, H], pl.BF16]],
             z: pl.Out[pl.Tensor[[rows, 3072], pl.BF16]]):
        chip(x, qw, zw, q, z, device=0)
    return host


def check_bits(left, right, tail):
    changed = left.view(torch.int16) != right.view(torch.int16)
    return {"different": int(changed.count_nonzero()), "tail_different": int(changed[-tail:].count_nonzero()),
            "reference_finite": bool(torch.isfinite(left).all()), "paired_finite": bool(torch.isfinite(right).all())}


def main():
    torch.set_num_threads(2)
    bf16 = torch.bfloat16
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    output_specs = {rows: (((rows, H), bf16), ((rows, 3072), bf16)) for rows in WIDTHS}
    programs = {}
    for rows in WIDTHS:
        specs = (((rows, H), bf16), ((H, H), bf16), ((3072, H), bf16), *output_specs[rows])
        inputs = [torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in specs]
        for mode, panel_k in zip(MODES, (0, 256), strict=True):
            compiled = program(rows, panel_k).compile(*inputs, config=config)
            _assemble_chip_callables(compiled)
            programs[rows, mode] = compiled
    if "--compile-only" in sys.argv:
        return

    root = Path("/data/disk/wangzili/orthrus-qwen38-eval-model-1d4bf0f")
    text = TextWeights(root)
    host = {rows: [torch.empty(shape, dtype=dtype).share_memory_() for shape, dtype in output_specs[rows]]
            for rows in WIDTHS}
    generator = torch.Generator().manual_seed(7302)
    report = {"source": Path("source-sha").read_text().strip(),
              "card": os.environ["ASCEND_RT_VISIBLE_DEVICES"], "complete": False, "checks": []}
    with DistributedWorker(list(programs.values()), config=config, persistent=True,
                           inherited_host_tensors=[value for values in host.values() for value in values]) as worker:
        inputs = {rows: worker.alloc_tensor((rows, H), bf16,
                   init=(torch.randn((rows, H), generator=generator) * 0.8).bfloat16()) for rows in WIDTHS}
        for layer in (0, 32, 60):
            for rank in (0, 1):
                qkv = text.tp_slice(text.layer(layer, "linear_attn.in_proj_qkv.weight"), "qkv", rank)
                z = text.tp_slice(text.layer(layer, "linear_attn.in_proj_z.weight"), "column", rank)
                weights = (qkv, z)
                resident = [worker.alloc_tensor(w.shape, w.dtype, init=w) for w in weights]
                try:
                    for rows in WIDTHS:
                        outputs = {mode: [worker.alloc_tensor(shape, dtype,
                                         init=torch.full(shape, float("nan"), dtype=dtype))
                                         for shape, dtype in output_specs[rows]] for mode in MODES}
                        durations = defaultdict(list)
                        try:
                            for trial in range(10):
                                order = MODES if trial % 2 == 0 else MODES[::-1]
                                for mode in order:
                                    start = monotonic_ns()
                                    worker.run(programs[rows, mode], inputs[rows], *resident,
                                               *outputs[mode], config=config)
                                    if trial >= 2:
                                        durations[mode].append((monotonic_ns() - start) / 1e3)
                            result = {}
                            for mode in MODES:
                                for dst, src in zip(host[rows], outputs[mode], strict=True):
                                    worker.copy_from(dst.data_ptr(), src.data_ptr, dst.nbytes)
                                result[mode] = [value.clone() for value in host[rows]]
                        finally:
                            for group in outputs.values():
                                for tensor in group:
                                    worker.free_tensor(tensor)
                        row = dict(layer=layer, rank=rank, rows=rows,
                                   median_us={key: median(value) for key, value in durations.items()},
                                   samples_us=durations,
                                   precision={mode: [check_bits(left, right, 16) for left, right in zip(
                                       result["reference"], result[mode], strict=True)] for mode in MODES[1:]})
                        report["checks"].append(row)
                        print(layer, rank, rows, row["median_us"], row["precision"], flush=True)
                finally:
                    for tensor in resident:
                        worker.free_tensor(tensor)
    report["complete"] = True
    Path("projections.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
