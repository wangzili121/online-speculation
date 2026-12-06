"""Benchmark exact Q/K/V projection changes for 1 and 32 active K8 blocks."""
import hashlib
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
from serving import model as reference_model
from serving.model import linear_bf16_m16, linear_projection_pair_m128
from serving.weight import TextWeights
import torch

from qkv import make_draft_qkv

MODEL = Path("/data/disk/models/Qwen3.8-27B")
HIDDEN = 5120
WIDTHS = (6144, 512, 512)
ROWS = (16, 256)
LAYERS = (3, 31, 63)


def make_program(rows, combined):
    qkv = make_draft_qkv(rows)

    @pl.jit.inline
    def small(x: pl.Tensor, weight: pl.Tensor, output: pl.Tensor):
        linear_bf16_m16(x, weight, output, True)

    @pl.jit.inline
    def wide(x: pl.Tensor, weight: pl.Tensor, output: pl.Tensor):
        linear_projection_pair_m128(x, weight, output, use_row_bands=True)

    projection = small if rows == 16 else wide

    @pl.jit(auto_scope=False)
    def chip(x: pl.Tensor[[rows, HIDDEN], pl.BF16],
             qw: pl.Tensor[[6144, HIDDEN], pl.BF16], kw: pl.Tensor[[512, HIDDEN], pl.BF16],
             vw: pl.Tensor[[512, HIDDEN], pl.BF16], q: pl.Out[pl.Tensor[[rows, 6144], pl.BF16]],
             k: pl.Out[pl.Tensor[[rows, 512], pl.BF16]], v: pl.Out[pl.Tensor[[rows, 512], pl.BF16]]):
        if combined:
            qkv(x, qw, kw, vw, q, k, v)
        else:
            projection(x, qw, q)
            projection(x, kw, k)
            projection(x, vw, v)

    @pl.jit.host
    def host(x: pl.Tensor[[rows, HIDDEN], pl.BF16],
             qw: pl.Tensor[[6144, HIDDEN], pl.BF16], kw: pl.Tensor[[512, HIDDEN], pl.BF16],
             vw: pl.Tensor[[512, HIDDEN], pl.BF16], q: pl.Out[pl.Tensor[[rows, 6144], pl.BF16]],
             k: pl.Out[pl.Tensor[[rows, 512], pl.BF16]], v: pl.Out[pl.Tensor[[rows, 512], pl.BF16]]):
        chip(x, qw, kw, vw, q, k, v, device=0)

    return host


def main():
    torch.set_num_threads(2)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    programs = {}
    for rows in ROWS:
        shapes = [(rows, HIDDEN), *((n, HIDDEN) for n in WIDTHS), *((rows, n) for n in WIDTHS)]
        inputs = [torch.empty(shape, dtype=torch.bfloat16, device="meta") for shape in shapes]
        for mode in ("separate", "combined"):
            kernel = make_program(rows, mode == "combined").compile(*inputs, config=config)
            _assemble_chip_callables(kernel)
            programs[rows, mode] = kernel
            print("Compiled", rows, mode, flush=True)
    if "--compile-only" in sys.argv:
        return
    ref = Path(reference_model.__file__)
    report = dict(
        card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        source_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),
        model_index_sha256=hashlib.sha256((MODEL / "model.safetensors.index.json").read_bytes()).hexdigest(),
        timings=[], complete=False,
    )
    rng = torch.Generator().manual_seed(1984)
    text = TextWeights(MODEL)
    host = {rows: [torch.empty((rows, n), dtype=torch.bfloat16).share_memory_() for n in WIDTHS] for rows in ROWS}

    with DistributedWorker(list(programs.values()), config=config, persistent=True,
                           inherited_host_tensors=[x for group in host.values() for x in group]) as worker:
        activations, outputs = {}, {}
        for rows in ROWS:
            x = (torch.randn((rows, HIDDEN), generator=rng) * 0.5).bfloat16()
            x[0].zero_()
            x[-1] *= 4
            activations[rows] = worker.alloc_tensor(x.shape, x.dtype, init=x)
            outputs[rows] = [worker.alloc_tensor(dst.shape, dst.dtype) for dst in host[rows]]
        for layer in LAYERS:
            for rank in (0, 1):
                weights = [text.tp_slice(text.layer(layer, f"self_attn.{part}_proj.weight"), "column", rank)
                           .contiguous() for part in ("q", "k", "v")]
                assert all(w.shape == (width, HIDDEN) and w.dtype == torch.bfloat16
                           for w, width in zip(weights, WIDTHS, strict=True))
                resident = [worker.alloc_tensor(w.shape, w.dtype, init=w) for w in weights]
                for rows in ROWS:
                    observed = {}
                    wall = {"separate": [], "combined": []}
                    for trial in range(13):
                        for mode in wall:
                            start = monotonic_ns()
                            worker.run(programs[rows, mode], activations[rows], *resident, *outputs[rows],
                                       config=config)
                            if trial >= 3:
                                wall[mode].append((monotonic_ns() - start) / 1000)
                            if trial == 12:
                                for dst, src in zip(host[rows], outputs[rows], strict=True):
                                    worker.copy_from(dst.data_ptr(), src.data_ptr, dst.nbytes)
                                observed[mode] = [tensor.clone() for tensor in host[rows]]
                    part_checks = {part: {
                            "exact": torch.equal(a.view(torch.int16), b.view(torch.int16)),
                            "max_abs": (a.float() - b.float()).abs().max().item(),
                        } for part, a, b in zip(("q", "k", "v"), observed["separate"], observed["combined"], strict=True)}
                    sample = dict(layer=layer, rank=rank, rows=rows, precision=part_checks)
                    print(sample, flush=True)
                    sample.update(wall_us=wall, median_wall_us={mode: median(values) for mode, values in wall.items()})
                    report["timings"].append(sample)
                for t in resident:
                    worker.free_tensor(t)
    report["complete"] = True
    Path("draft-qkv.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
