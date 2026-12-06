"""A2 resident A/B for wide and single-request draft GDN gate parameters."""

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

from gates import fused_draft_gates


MODEL = Path("/data/disk/models/Qwen3.8-27B")
WIDTHS = (16, 256)
LAYERS = (0, 21, 62)


def make_program(rows, fused):
    @pl.jit.inline
    def reference(x: pl.Tensor, aw: pl.Tensor, bw: pl.Tensor, alpha: pl.Tensor, dt: pl.Tensor,
                  decay: pl.Tensor, beta: pl.Tensor):
        a = pl.create_tensor([rows, 128], dtype=pl.BF16)
        b = pl.create_tensor([rows, 128], dtype=pl.BF16)
        if rows == 16:
            linear_bf16_m16(x, aw, a, True)
            linear_bf16_m16(x, bw, b, True)
        else:
            linear_projection_pair_m128(x, aw, a, use_row_bands=True)
            linear_projection_pair_m128(x, bw, b, use_row_bands=True)
        with pl.spmd(rows // 16, name_hint="orthrus_tp2_gdn_parameters"):
            row = pl.tile.get_block_idx() * 16
            av = pl.cast(pl.slice(a, [16, 32], [row, 0]), pl.FP32)
            bv = pl.cast(pl.slice(b, [16, 32], [row, 0]), pl.FP32)
            bias = pl.cast(pl.slice(dt, [1, 32], [0, 0]), pl.FP32)
            shifted = pl.col_expand_add(av, bias)
            softplus = pl.add(pl.maximum(shifted, 0.), pl.log(pl.add(pl.exp(pl.neg(pl.abs(shifted))), 1.)))
            decay[row:row + 16, 0:32] = pl.neg(pl.col_expand_mul(softplus, pl.exp(alpha)))
            value = pl.div(pl.full([16, 32], pl.FP32, value=1.), pl.add(pl.exp(pl.neg(bv)), 1.),
                           high_precision=True)
            beta[row:row + 16, 0:32] = pl.cast(pl.cast(value, pl.BF16, mode="rint"), pl.FP32)

    k_tile = 512 if rows == 16 else 256

    @pl.jit(auto_scope=False)
    def chip(x: pl.Tensor[[rows, 5120], pl.BF16],
             aw: pl.Tensor[[128, 5120], pl.BF16], bw: pl.Tensor[[128, 5120], pl.BF16],
             alpha: pl.Tensor[[1, 32], pl.FP32], dt: pl.Tensor[[1, 32], pl.BF16],
             decay: pl.Out[pl.Tensor[[rows, 32], pl.FP32]], beta: pl.Out[pl.Tensor[[rows, 32], pl.FP32]]):
        if fused:
            fused_draft_gates(x, aw, bw, alpha, dt, decay, beta, rows, k_tile)
        else:
            reference(x, aw, bw, alpha, dt, decay, beta)

    @pl.jit.host
    def host(x: pl.Tensor[[rows, 5120], pl.BF16],
             aw: pl.Tensor[[128, 5120], pl.BF16], bw: pl.Tensor[[128, 5120], pl.BF16],
             alpha: pl.Tensor[[1, 32], pl.FP32], dt: pl.Tensor[[1, 32], pl.BF16],
             decay: pl.Out[pl.Tensor[[rows, 32], pl.FP32]], beta: pl.Out[pl.Tensor[[rows, 32], pl.FP32]]):
        chip(x, aw, bw, alpha, dt, decay, beta, device=0)
    return host


def specs(rows):
    weight = ((128, 5120), torch.bfloat16)
    result = ((rows, 32), torch.float32)
    return [((rows, 5120), torch.bfloat16), weight, weight,
            ((1, 32), torch.float32), ((1, 32), torch.bfloat16), result, result]


def model_gates(text, layer, rank):
    a, b = [text.tp_slice(text.layer(layer, f"linear_attn.in_proj_{name}.weight"), "column", rank)
            for name in ("a", "b")]
    aw, bw = [torch.nn.functional.pad(value, (0,0,0,128-value.shape[0])).bfloat16() for value in (a,b)]
    alpha = text.tp_slice(text.layer(layer,"linear_attn.A_log"), "column", rank).float()
    dt = text.tp_slice(text.layer(layer,"linear_attn.dt_bias"), "column", rank).bfloat16()
    params = [torch.nn.functional.pad(value.reshape(1,-1),(0,32-value.numel())) for value in (alpha,dt)]
    return aw,bw,*params


def main():
    torch.set_num_threads(2)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    compiled = {}
    for rows in WIDTHS:
        meta = [torch.empty(shape,dtype=dtype,device="meta") for shape,dtype in specs(rows)]
        for key in ("reference","fused"):
            program = make_program(rows,key=="fused").compile(*meta,config=config)
            _assemble_chip_callables(program)
            compiled[rows,key] = program
            print("Compiled",rows,key,flush=True)
    if "--compile-only" in sys.argv:
        return
    rng = torch.Generator().manual_seed(51928)
    text = TextWeights(MODEL)
    host = {rows:[torch.empty(shape,dtype=dtype).share_memory_() for shape,dtype in specs(rows)[-2:]]
            for rows in WIDTHS}
    cases = []
    with DistributedWorker(list(compiled.values()),config=config,persistent=True,
                           inherited_host_tensors=[x for group in host.values() for x in group]) as worker:
        prepared = {}
        for rows in WIDTHS:
            x = torch.randn((rows,5120),generator=rng).bfloat16()
            x[0].zero_()
            x[-1] *= 4
            prepared[rows] = [worker.alloc_tensor(x.shape,x.dtype,init=x),
                              *(worker.alloc_tensor(y.shape,y.dtype) for y in host[rows])]
        for layer in LAYERS:
            for rank in (0,1):
                weights = model_gates(text,layer,rank)
                resident = [worker.alloc_tensor(w.shape,w.dtype,init=w) for w in weights]
                for rows in WIDTHS:
                    x,*out = prepared[rows]
                    records, timings = {}, {"reference": [], "fused": []}
                    for trial in range(13):
                        for key in timings:
                            start = monotonic_ns()
                            worker.run(compiled[rows,key],x,*resident,*out,config=config)
                            if trial >= 3:
                                timings[key].append((monotonic_ns()-start)/1e3)
                            if trial == 12:
                                for dst,src in zip(host[rows],out,strict=True):
                                    worker.copy_from(dst.data_ptr(),src.data_ptr,dst.nbytes)
                                records[key] = [tensor.clone() for tensor in host[rows]]
                    accuracy = {name:dict(exact=torch.equal(a.view(torch.int32),b.view(torch.int32)),
                                          max_abs=(a-b).abs().max().item())
                                for name,a,b in zip(("decay","beta"),records["reference"],records["fused"],strict=True)}
                    case=dict(layer=layer,rank=rank,rows=rows,accuracy=accuracy,
                              median_us={k:median(v) for k,v in timings.items()}, raw_us=timings)
                    print({k:v for k,v in case.items() if k!="raw_us"},flush=True)
                    cases.append(case)
                for tensor in resident:
                    worker.free_tensor(tensor)
        for group in prepared.values():
            for tensor in group:
                worker.free_tensor(tensor)
    index=hashlib.sha256((MODEL/"model.safetensors.index.json").read_bytes()).hexdigest()
    Path("draft-gdn-gates.json").write_text(json.dumps(dict(card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        source=hashlib.sha256(Path(reference_model.__file__).read_bytes()).hexdigest(),
        model_index=index,cases=cases),indent=2)+"\n")


if __name__=="__main__":
    main()
