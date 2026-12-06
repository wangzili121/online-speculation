"""Compare the released mixed FFN with a paired body and the existing M16 tail."""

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
    ffn_gate_up_nz_m16_tail,
    ffn_gate_up_nz_prefill,
    ffn_paired_prefill_with_tail,
    linear_partial_m128_ffn_wide,
    linear_partial_m16_ffn_tail,
)
from serving.weight import TextWeights, interleave_gate_up, pack_nz_matrix
import torch


H = 5120
WIDTHS = (272, 528, 784)
MODES = ("reference", "paired")


def program(rows, paired):
    @pl.jit(auto_scope=False)
    def chip(x: pl.Tensor[[rows, H], pl.BF16],
             gate: pl.Tensor[[1, 17408, H], pl.BF16, pl.NZ],
             down: pl.Tensor[[H, 8704], pl.BF16],
             middle: pl.Out[pl.Tensor[[rows, 8704], pl.BF16]],
             output: pl.Out[pl.Tensor[[rows, H], pl.FP32]]):
        if paired:
            ffn_paired_prefill_with_tail(x, gate, down, middle, output)
        else:
            with pl.scope():
                ffn_gate_up_nz_prefill(x, gate, middle, 24)
                ffn_gate_up_nz_m16_tail(x, gate, middle)
            with pl.scope():
                linear_partial_m128_ffn_wide(middle, down, output)
                linear_partial_m16_ffn_tail(middle, down, output)

    @pl.jit.host
    def host(x: pl.Tensor[[rows, H], pl.BF16],
             gate: pl.Tensor[[1, 17408, H], pl.BF16, pl.NZ],
             down: pl.Tensor[[H, 8704], pl.BF16],
             middle: pl.Out[pl.Tensor[[rows, 8704], pl.BF16]],
             output: pl.Out[pl.Tensor[[rows, H], pl.FP32]]):
        chip(x, gate, down, middle, output, device=0)
    return host


def check_bits(left, right, tail):
    ints = torch.int16 if left.dtype == torch.bfloat16 else torch.int32
    changed = left.view(ints) != right.view(ints)
    return {"different": int(changed.count_nonzero()), "tail_different": int(changed[-tail:].count_nonzero()),
            "reference_finite": bool(torch.isfinite(left).all()), "paired_finite": bool(torch.isfinite(right).all())}


def main():
    torch.set_num_threads(2)
    bf16, fp32 = torch.bfloat16, torch.float32
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    output_specs = {rows: (((rows, 8704), bf16), ((rows, H), fp32)) for rows in WIDTHS}
    programs = {}
    for rows in WIDTHS:
        specs = (((rows, H), bf16), ((1, 17408, H), bf16), ((H, 8704), bf16), *output_specs[rows])
        inputs = [torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in specs]
        for mode in MODES:
            compiled = program(rows, mode == "paired").compile(*inputs, config=config)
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
        for layer in (0, 32, 63):
            for rank in (0, 1):
                gate, up = (text.tp_slice(text.layer(layer, f"mlp.{key}_proj.weight"), "column", rank)
                            for key in ("gate", "up"))
                down = text.tp_slice(text.layer(layer, "mlp.down_proj.weight"), "row", rank)
                weights = (pack_nz_matrix(interleave_gate_up(gate, up)).unsqueeze(0), down)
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
                                   precision=[check_bits(left, right, 16) for left, right in zip(
                                       result["reference"], result["paired"], strict=True)])
                        report["checks"].append(row)
                        print(layer, rank, rows, row["median_us"], row["precision"], flush=True)
                finally:
                    for tensor in resident:
                        worker.free_tensor(tensor)
    report["complete"] = True
    Path("projections.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
