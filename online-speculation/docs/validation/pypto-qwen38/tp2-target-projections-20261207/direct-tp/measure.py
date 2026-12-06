"""Measure paired down projection plus an exact FP32 collective across two A2 ranks."""

import json
import os
from pathlib import Path
from statistics import median
import sys
from time import monotonic_ns
import pypto.language as pl
import pypto.language.distributed as pld
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig, StackedDeviceTensor
from pypto.runtime.distributed_runner import _assemble_chip_callables
from serving.model import linear_partial_down_pair_m128, tp_finish, tp_sum_with_epilogue
from serving.weight import TextWeights
import torch
from direct import H, down_direct

ROOT = Path("/data/disk/wangzili/orthrus-qwen38-eval-model-1d4bf0f")
INNER = 8704
WIDTHS = (256, 1024)
STEPS = 4


def graph(rows, direct):
    @pl.jit.inline(auto_scope=False)
    def separated(x: pl.Tensor, w: pl.Tensor, window: pld.DistributedTensor[[16384,H],pl.FP32],
                  signal: pld.DistributedTensor[[2,1],pl.INT32], out: pl.Tensor,
                  residual: pl.Tensor, rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32]):
        partial = pl.create_tensor([rows,H], dtype=pl.FP32)
        linear_partial_down_pair_m128(x,w,partial)
        return tp_sum_with_epilogue(partial,window,signal,out,rank,epoch,rows,residual,
                                    add_residual=True,fuse_publish=False,clear_draft_tail=False,prefer_full_rows=0)

    operation = down_direct if direct else separated

    @pl.jit(auto_scope=False)
    def chip(x: pl.Tensor[[rows,INNER],pl.BF16], w: pl.Tensor[[H,INNER],pl.BF16],
             residual: pl.Tensor[[rows,H],pl.BF16], out: pl.Out[pl.Tensor[[rows,H],pl.BF16]],
             window: pld.DistributedTensor[[16384,H],pl.FP32], signal: pld.DistributedTensor[[2,1],pl.INT32],
             rank: pl.Scalar[pl.INT32]):
        for i in pl.range(STEPS):
            operation(x,w,window,signal,out,residual,rank,i+1)
        tp_finish(signal,rank,STEPS)
        return out

    @pl.jit.host
    def host(x: pl.Tensor[[2,rows,INNER],pl.BF16], w: pl.Tensor[[2,H,INNER],pl.BF16],
             residual: pl.Tensor[[2,rows,H],pl.BF16], out: pl.Out[pl.Tensor[[2,rows,H],pl.BF16]]):
        buffer = pld.alloc_window_buffer([16384,H],dtype=pl.FP32)
        credits = pld.alloc_window_buffer([2,1],dtype=pl.INT32)
        for rank in pl.range(2):
            window = pld.window(buffer,[16384,H],dtype=pl.FP32)
            signal = pld.window(credits,[2,1],dtype=pl.INT32)
            chip(x[rank],w[rank],residual[rank],out[rank],window,signal,rank,device=rank)

    return host


def main():
    torch.set_num_threads(2)
    config=RunConfig(platform="a2a3",distributed_config=DistributedConfig(device_ids=[0,1]))
    args={rows: [(2,rows,INNER),(2,H,INNER),(2,rows,H),(2,rows,H)] for rows in WIDTHS}
    programs={(rows,mode):graph(rows,mode=="direct").compile(
               *(torch.empty(shape,dtype=torch.bfloat16,device="meta") for shape in args[rows]),config=config)
               for rows in WIDTHS for mode in ("baseline","direct")}
    for program in programs.values():
        _assemble_chip_callables(program)
    if "--compile-only" in sys.argv:
        return

    def stacked(worker,shape,source=None):
        shards=tuple(worker.alloc_tensor(shape[1:],torch.bfloat16,
                     init=source[rank] if source is not None else None,worker_id=rank) for rank in range(2))
        return StackedDeviceTensor(shards,shape,(0,1))

    g=torch.Generator().manual_seed(79321)
    host={rows:torch.empty(args[rows][-1],dtype=torch.bfloat16).share_memory_() for rows in WIDTHS}
    model=TextWeights(ROOT)
    cases=[]
    with DistributedWorker(list(programs.values()),config=config,persistent=True,
                           inherited_host_tensors=list(host.values())) as worker:
        allocated={}
        for rows in WIDTHS:
            random_input=(torch.randn(args[rows][0],generator=g)*0.8).bfloat16()
            skip=(torch.randn(args[rows][2],generator=g)*0.2).bfloat16()
            allocated[rows]=[stacked(worker,args[rows][0],random_input),
                             stacked(worker,args[rows][2],skip),stacked(worker,args[rows][3])]
        for layer in (0,32,60):
            matrix=model.layer(layer,"mlp.down_proj.weight")
            weights=stacked(worker,args[256][1],[model.tp_slice(matrix,"row",rank) for rank in range(2)])
            try:
                for rows in WIDTHS:
                    x,skip,out=allocated[rows]
                    timings={"baseline":[],"direct":[]}
                    outputs={}
                    for index in range(10):
                        order=("baseline","direct") if index%2==0 else ("direct","baseline")
                        for mode in order:
                            begin=monotonic_ns()
                            worker.run(programs[rows,mode],x,weights,skip,out,config=config)
                            if index>=2:
                                timings[mode].append((monotonic_ns()-begin)/1e6/STEPS)
                            if index==9:
                                for rank in range(2):
                                    target=host[rows][rank]
                                    worker.copy_from(target.data_ptr(),out.shards[rank].data_ptr,
                                                     target.nbytes,worker_id=rank)
                                outputs[mode]=host[rows].clone()
                    equal=bool(torch.equal(outputs["baseline"],outputs["direct"]))
                    delta=(outputs["baseline"].float()-outputs["direct"].float()).abs().max().item()
                    row=dict(layer=layer,rows=rows,exact=equal,max_abs=delta,
                             median_ms={key:median(v) for key,v in timings.items()},samples_ms=timings)
                    cases.append(row)
                    print("Direct TP",layer,rows,row["median_ms"],equal,delta,flush=True)
            finally:
                for rank,handle in enumerate(weights.shards):
                    worker.free_tensor(handle,worker_id=rank)
    Path("direct-tp.json").write_text(json.dumps(dict(cards=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                         rounds=STEPS,complete=True,samples=cases),indent=2)+"\n")


if __name__=="__main__":
    main()
