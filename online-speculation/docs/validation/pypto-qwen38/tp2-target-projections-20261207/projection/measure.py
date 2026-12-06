"""Measure the unchanged-weight Q/Z and FFN blocks used by the target prototype."""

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
    linear_bf16_qz_fused,
    linear_partial_down_pair_m128,
    linear_projection_pair_m128,
    ffn_gate_up_nz_m128,
    linear_partial_m64,
    prefill_gate_up_pair_rows,
)
from serving.weight import TextWeights, interleave_gate_up, pack_nz_matrix
import torch

ROOT = Path("/data/disk/wangzili/orthrus-qwen38-eval-model-1d4bf0f")
H = 5120
WIDTHS = (256, 1024)
MODES = ("reference", "paired")


def program(rows, pair):
    @pl.jit(auto_scope=False)
    def chip(x: pl.Tensor[[rows, H], pl.BF16],
             gate: pl.Tensor[[1, 17408, H], pl.BF16, pl.NZ],
             down: pl.Tensor[[H, 8704], pl.BF16],
             qw: pl.Tensor[[H, H], pl.BF16], zw: pl.Tensor[[3072, H], pl.BF16],
             hidden: pl.Out[pl.Tensor[[rows, H], pl.FP32]], q: pl.Out[pl.Tensor[[rows, H], pl.BF16]],
             z: pl.Out[pl.Tensor[[rows, 3072], pl.BF16]], qz_only: pl.Scalar[pl.INT32]):
        if qz_only == 1:
            if pair:
                linear_projection_pair_m128(x, qw, q, use_row_bands=True)
                linear_projection_pair_m128(x, zw, z, use_row_bands=True)
            else:
                linear_bf16_qz_fused(x, qw, zw, q, z, m_tile=32)
        else:
            mid = pl.create_tensor([rows, 8704], dtype=pl.BF16)
            if pair:
                with pl.scope():
                    prefill_gate_up_pair_rows(x, gate, mid)
                with pl.scope():
                    linear_partial_down_pair_m128(mid, down, hidden)
            else:
                ffn_gate_up_nz_m128(x, gate, mid, 16, 64, 128, tail_only=False)
                linear_partial_m64(mid, down, hidden, 1)

    @pl.jit.host
    def host(x: pl.Tensor[[rows, H], pl.BF16], gate: pl.Tensor[[1, 17408, H], pl.BF16],
             down: pl.Tensor[[H, 8704], pl.BF16], qw: pl.Tensor[[H, H], pl.BF16],
             zw: pl.Tensor[[3072, H], pl.BF16], h: pl.Out[pl.Tensor[[rows, H], pl.FP32]],
             q: pl.Out[pl.Tensor[[rows, H], pl.BF16]], z: pl.Out[pl.Tensor[[rows, 3072], pl.BF16]],
             qz_only: pl.Scalar[pl.INT32]):
        chip(x, gate, down, qw, zw, h, q, z, qz_only, device=0)
    return host


def compare(a, b):
    delta = (a.float() - b.float()).abs()
    return {"elements": a.numel(), "max_abs": delta.max().item(),
            "exact": bool(torch.equal(a, b)), "different": torch.count_nonzero(delta).item(),
            "bf16_exact": bool(torch.equal(a.bfloat16(), b.bfloat16()))}


def main():
    torch.set_num_threads(2)
    bf16, fp32 = torch.bfloat16, torch.float32
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    weight_specs = [((1,17408,H),bf16), ((H,8704),bf16), ((H,H),bf16), ((3072,H),bf16)]
    args, programs = {}, {}
    for rows in WIDTHS:
        args[rows] = [((rows,H),bf16), *weight_specs, ((rows,H),fp32), ((rows,H),bf16), ((rows,3072),bf16)]
        meta = [torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in args[rows]]
        for mode in MODES:
            compiled = program(rows, mode == "paired").compile(*meta, 0, config=config)
            _assemble_chip_callables(compiled)
            programs[rows,mode] = compiled
    if "--compile-only" in sys.argv:
        return
    g = torch.Generator().manual_seed(7302)
    host = {rows: [torch.empty(shape, dtype=dtype).share_memory_() for shape,dtype in args[rows][-3:]]
            for rows in WIDTHS}
    text = TextWeights(ROOT)
    checks = []
    with DistributedWorker(list(programs.values()), config=config, persistent=True,
                           inherited_host_tensors=[x for parts in host.values() for x in parts]) as worker:
        inputs = {rows: worker.alloc_tensor((rows,H), bf16,
                    init=(torch.randn((rows,H), generator=g)*0.8).bfloat16()) for rows in WIDTHS}
        output = {rows: [worker.alloc_tensor(shape,dtype) for shape,dtype in args[rows][-3:]] for rows in WIDTHS}
        for layer in (0,32,60):
            gate, up = (text.tp_slice(text.layer(layer, f"mlp.{key}_proj.weight"), "column", 0)
                        for key in ("gate", "up"))
            down = text.tp_slice(text.layer(layer, "mlp.down_proj.weight"), "row", 0)
            qkv = text.tp_slice(text.layer(layer, "linear_attn.in_proj_qkv.weight"), "qkv", 0)
            zw = text.tp_slice(text.layer(layer, "linear_attn.in_proj_z.weight"), "column", 0)
            weights = [pack_nz_matrix(interleave_gate_up(gate, up)).unsqueeze(0), down, qkv, zw]
            resident = [worker.alloc_tensor(w.shape,w.dtype,init=w) for w in weights]
            try:
                for rows in WIDTHS:
                    values = [inputs[rows], *resident, *output[rows]]
                    for qz_only in (0,1):
                        responses = {}
                        durations = defaultdict(list)
                        for trial in range(10):
                            for mode in MODES[::1 if trial % 2 == 0 else -1]:
                                t = monotonic_ns()
                                worker.run(programs[rows,mode], *values, qz_only, config=config)
                                if trial >= 2:
                                    durations[mode].append((monotonic_ns()-t)/1e3)
                                if trial == 9:
                                    relevant = (1,2) if qz_only else (0,)
                                    for i in relevant:
                                        dst, src = host[rows][i], output[rows][i]
                                        worker.copy_from(dst.data_ptr(),src.data_ptr,dst.nbytes)
                                    responses[mode] = [host[rows][i].clone() for i in relevant]
                        row = dict(layer=layer, rows=rows, kind="qz" if qz_only else "ffn",
                                   median_us={k:median(v) for k,v in durations.items()},
                                   samples_us=durations,
                                   precision=[compare(a,b) for a,b in zip(
                                       responses["reference"],responses["paired"],strict=True)])
                        print(row["layer"], rows, row["kind"], row["median_us"], row["precision"],flush=True)
                        checks.append(row)
            finally:
                for tensor in resident:
                    worker.free_tensor(tensor)
    Path("projections.json").write_text(json.dumps(dict(card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
              complete=True, checks=checks), indent=2)+"\n")


if __name__ == "__main__":
    main()
