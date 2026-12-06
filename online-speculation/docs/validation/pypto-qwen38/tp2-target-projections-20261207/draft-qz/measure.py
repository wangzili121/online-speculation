"""Compare shared-input Q/Z projection on the small draft shapes."""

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
from serving.model import linear_bf16_qz_decode_fixpipe, linear_bf16_m16, linear_bf16_m32
from serving.weight import TextWeights
import torch

ROOT = Path("/data/disk/wangzili/orthrus-qwen38-eval-model-1d4bf0f")
H = 5120
WIDTHS = (16, 32, 64)
MODES = ("reference", "paired")


def program(rows, pair):
    @pl.jit.inline
    def project_wide(x: pl.Tensor, weight: pl.Tensor, out: pl.Tensor):
        width = pl.tensor.dim(weight, 0)
        inner = pl.tensor.dim(weight, 1)
        launch_blocks = pl.min(width // 128, 64)
        with pl.spmd(launch_blocks, name_hint="orthrus_wide_projection_prefetch"):
            for panel in pl.range(pl.tile.get_block_idx(), width // 128, launch_blocks):
                col = panel * 128
                acc = pl.create_tensor([rows, 128], dtype=pl.FP32)
                for k in pl.pipeline(0, inner // 512, stage=2):
                    activation = pl.slice(x, [rows, 512], [0, k * 512])
                    coefficients = pl.slice(weight, [128, 512], [col, k * 512])
                    acc = pl.matmul_acc(acc, activation, coefficients, b_trans=True, init_cond=k == 0)
                out[:rows, col:col + 128] = pl.cast(acc, pl.BF16, mode="rint")
        return out

    @pl.jit.inline
    def project_m16(x: pl.Tensor, w: pl.Tensor, out: pl.Tensor):
        return linear_bf16_m16(x, w, out, True)

    project = {16:project_m16, 32:linear_bf16_m32, 64:project_wide}[rows]

    @pl.jit(auto_scope=False)
    def chip(x: pl.Tensor[[rows, H], pl.BF16], qw: pl.Tensor[[H, H], pl.BF16],
             zw: pl.Tensor[[3072, H], pl.BF16], q: pl.Out[pl.Tensor[[rows, H], pl.BF16]],
             z: pl.Out[pl.Tensor[[rows, 3072], pl.BF16]]):
        if pair:
            linear_bf16_qz_decode_fixpipe(x, qw, zw, q, z, rows)
        else:
            project(x, qw, q)
            project(x, zw, z)

    @pl.jit.host
    def host(x: pl.Tensor[[rows, H], pl.BF16], qw: pl.Tensor[[H, H], pl.BF16],
             zw: pl.Tensor[[3072, H], pl.BF16], q: pl.Out[pl.Tensor[[rows, H], pl.BF16]],
             z: pl.Out[pl.Tensor[[rows, 3072], pl.BF16]]):
        chip(x, qw, zw, q, z, device=0)
    return host


def compare(a, b):
    delta = (a.float() - b.float()).abs()
    return {"elements": a.numel(), "max_abs": delta.max().item(),
            "exact": bool(torch.equal(a, b)), "different": torch.count_nonzero(delta).item(),
            "bf16_exact": bool(torch.equal(a.bfloat16(), b.bfloat16()))}


def main():
    torch.set_num_threads(2)
    bf16 = torch.bfloat16
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    weight_specs = [((H,H),bf16), ((3072,H),bf16)]
    args, programs = {}, {}
    for rows in WIDTHS:
        args[rows] = [((rows,H),bf16), *weight_specs, ((rows,H),bf16), ((rows,3072),bf16)]
        meta = [torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in args[rows]]
        for mode in MODES:
            compiled = program(rows, mode == "paired").compile(*meta, config=config)
            _assemble_chip_callables(compiled)
            programs[rows,mode] = compiled
    if "--compile-only" in sys.argv:
        return
    g = torch.Generator().manual_seed(7302)
    host = {rows: [torch.empty(shape, dtype=dtype).share_memory_() for shape,dtype in args[rows][-2:]]
            for rows in WIDTHS}
    text = TextWeights(ROOT)
    checks = []
    with DistributedWorker(list(programs.values()), config=config, persistent=True,
                           inherited_host_tensors=[x for parts in host.values() for x in parts]) as worker:
        inputs = {rows: worker.alloc_tensor((rows,H), bf16,
                    init=(torch.randn((rows,H), generator=g)*0.8).bfloat16()) for rows in WIDTHS}
        output = {rows: [worker.alloc_tensor(shape,dtype) for shape,dtype in args[rows][-2:]] for rows in WIDTHS}
        for layer in (0,32,60):
            qkv = text.tp_slice(text.layer(layer, "linear_attn.in_proj_qkv.weight"), "qkv", 0)
            zw = text.tp_slice(text.layer(layer, "linear_attn.in_proj_z.weight"), "column", 0)
            weights = [qkv, zw]
            resident = [worker.alloc_tensor(w.shape,w.dtype,init=w) for w in weights]
            try:
                for rows in WIDTHS:
                    values = [inputs[rows], *resident, *output[rows]]
                    responses = {}
                    durations = defaultdict(list)
                    for trial in range(10):
                        for mode in MODES[::1 if trial % 2 == 0 else -1]:
                            t = monotonic_ns()
                            worker.run(programs[rows,mode], *values, config=config)
                            if trial >= 2:
                                durations[mode].append((monotonic_ns()-t)/1e3)
                            if trial == 9:
                                relevant = (0, 1)
                                for i in relevant:
                                    dst, src = host[rows][i], output[rows][i]
                                    worker.copy_from(dst.data_ptr(),src.data_ptr,dst.nbytes)
                                responses[mode] = [host[rows][i].clone() for i in relevant]
                    row = dict(layer=layer, rows=rows, kind="qz",
                               median_us={k:median(v) for k,v in durations.items()},
                               samples_us=durations,
                               precision=[compare(a,b) for a,b in zip(
                                   responses["reference"],responses["paired"],strict=True)])
                    print(row["layer"], rows, row["kind"], row["median_us"], row["precision"],flush=True)
                    checks.append(row)
            finally:
                for tensor in resident:
                    worker.free_tensor(tensor)
    Path("draft-aligned-qz.json").write_text(json.dumps(dict(card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
              complete=True, checks=checks), indent=2)+"\n")


if __name__ == "__main__":
    main()
