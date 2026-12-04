"""Compare the Q8 verifier's GDN AIV task count under four to eight active requests."""

from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from itertools import accumulate
import sys
from time import perf_counter_ns

import pypto.language as pl
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from pypto.runtime.distributed_runner import _assemble_chip_callables
import torch

from serving.model import delta_serial_prefix


LAYERS, ROWS, HEADS, KEY_HEADS, DIM, CAPACITY = 48, 64, 24, 8, 128, 8
WIDTH = HEADS*DIM
LAYERS_ROWS = LAYERS*ROWS
CASES = ((8, 8, 8, 8, 0, 0, 0, 0), (8, 8, 8, 8, 8, 8, 0, 0),
         (8, 8, 8, 8, 8, 8, 8, 8), (2, 7, 5, 8, 4, 3, 6, 1))


def make_graph(full_aiv):
    @pl.jit(auto_scope=False)
    def recurrent(conv: pl.Tensor, q: pl.Tensor, k: pl.Tensor, decay: pl.Tensor, beta: pl.Tensor,
                  counts: pl.Tensor, offsets: pl.Tensor, slots: pl.Tensor, resume: pl.Tensor,
                  state: pl.InOut[pl.Tensor], hist: pl.InOut[pl.Tensor], tape: pl.InOut[pl.Tensor]):
        for layer in pl.range(LAYERS):
            with pl.scope():
                start = layer*ROWS
                values = pl.slice(conv, [ROWS,5120], [start,0])
                queries = pl.slice(q, [ROWS,1024], [start,0])
                keys = pl.slice(k, [ROWS,1024], [start,0])
                gate = pl.slice(decay, [ROWS,32], [start,0])
                gain = pl.slice(beta, [ROWS,32], [start,0])
                out = pl.slice(tape, [ROWS,WIDTH], [start,0])
                delta_serial_prefix(values, queries, keys, gate, gain, counts, offsets, slots,
                                    state, hist, out, layer, 2, resume, 16, full_aiv)
        return tape

    @pl.jit.host
    def entry(conv: pl.Tensor, q: pl.Tensor, k: pl.Tensor, decay: pl.Tensor, beta: pl.Tensor,
              counts: pl.Tensor, offsets: pl.Tensor, slots: pl.Tensor, resume: pl.Tensor,
              state: pl.InOut[pl.Tensor], hist: pl.InOut[pl.Tensor], tape: pl.InOut[pl.Tensor]):
        return recurrent(conv,q,k,decay,beta,counts,offsets,slots,resume,state,hist,tape,device=0)

    return entry


def main():
    torch.manual_seed(274)
    torch.set_num_threads(4)
    cfg = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    bf, fp = torch.bfloat16, torch.float32
    input_shapes = (((LAYERS_ROWS,5120),bf), ((LAYERS_ROWS,1024),fp), ((LAYERS_ROWS,1024),fp),
                    ((LAYERS_ROWS,32),fp), ((LAYERS_ROWS,32),fp))
    int_shapes = (((CAPACITY,),torch.int32),)*4
    state_shape = (32,LAYERS,WIDTH,DIM)
    hist_shape = (4,2*CAPACITY,LAYERS,WIDTH,DIM)
    tape_shape = (LAYERS_ROWS,WIDTH)
    meta_shapes = (*input_shapes,*int_shapes,(state_shape,fp),(hist_shape,fp),(tape_shape,bf))
    spec = [torch.empty(shape,dtype=dtype,device="meta") for shape,dtype in meta_shapes]
    programs = [make_graph(cache).compile(*spec,config=cfg) for cache in (False, True)]
    for program in programs:
        _assemble_chip_callables(program)
    if "--compile-only" in sys.argv:
        return 0
    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    q,k = [torch.nn.functional.normalize(torch.randn(LAYERS_ROWS,KEY_HEADS,DIM),dim=-1).flatten(1)
           for _ in range(2)]
    conv = torch.randn(input_shapes[0][0]).mul_(.12).bfloat16()
    decay = -torch.rand(LAYERS_ROWS,32).pow_(2).mul_(0.5)
    beta = torch.rand(LAYERS_ROWS,32).bfloat16().float()
    initial = torch.randn(CAPACITY,LAYERS,WIDTH,DIM).mul_(.025).share_memory_()
    state_read = torch.empty_like(initial).share_memory_()
    tape_read = torch.empty(tape_shape,dtype=bf).share_memory_()
    slot_bytes = initial[0].nbytes
    with DistributedWorker(programs,config=cfg,persistent=True,
                           inherited_host_tensors=[initial,state_read,tape_read]) as worker:
        resident = [worker.alloc_tensor(x.shape,x.dtype,init=x) for x in (conv,q,k,decay,beta)]
        slots,resume = [worker.alloc_tensor((CAPACITY,),torch.int32,init=torch.tensor(x,dtype=torch.int32))
                        for x in (list(range(CAPACITY)), [0] * CAPACITY)]
        st = worker.alloc_tensor(state_shape,fp)
        hist = worker.alloc_tensor(hist_shape,fp)
        tape = worker.alloc_tensor(tape_shape,bf)
        cases = []
        for widths in CASES:
            count, offset = [worker.alloc_tensor((CAPACITY,),torch.int32,init=torch.tensor(x,dtype=torch.int32))
                             for x in (widths, (0, *accumulate(widths[:-1])))]
            outputs = []
            snapshots = []
            for program in programs:
                worker.copy_to(st.data_ptr,initial.data_ptr(),initial.nbytes)
                worker.run(program,*resident,count,offset,slots,resume,st,hist,tape,config=cfg)
                worker.copy_from(tape_read.data_ptr(),tape.data_ptr,tape_read.nbytes)
                worker.copy_from(state_read.data_ptr(),st.data_ptr,state_read.nbytes)
                active = tape_read.view(LAYERS,ROWS,WIDTH)[:,:sum(widths)]
                assert torch.isfinite(active).all() and torch.count_nonzero(active)
                outputs.append((active.clone(),sha256(memoryview(state_read.numpy()).cast("B")).hexdigest()))
                digest = sha256()
                for prefix in range(max(widths)-1):
                    for slot,width in enumerate(widths):
                        if prefix + 1 >= width:
                            continue
                        buf = state_read[slot]
                        worker.copy_from(buf.data_ptr(),hist.data_ptr,slot_bytes,
                                         src_offset=(CAPACITY*prefix+slot)*slot_bytes)
                        digest.update(memoryview(buf.numpy()).cast("B"))
                snapshots.append(digest.hexdigest())
            exact = outputs[0][0].view(torch.int16).equal(outputs[1][0].view(torch.int16))
            assert exact and outputs[0][1]==outputs[1][1] and snapshots[0]==snapshots[1], widths
            timings = [[],[]]
            for repeat in range(8):
                for variant in ((0,1) if repeat % 2 == 0 else (1,0)):
                    worker.copy_to(st.data_ptr,initial.data_ptr(),initial.nbytes)
                    start = perf_counter_ns()
                    worker.run(programs[variant],*resident,count,offset,slots,resume,st,hist,tape,config=cfg)
                    if repeat >= 2:
                        timings[variant].append((perf_counter_ns()-start)/1e6)
            result = dict(widths=widths, output_exact=exact, state_sha256=outputs[0][1],
                          snapshot_sha256=snapshots[0], median_ms=list(map(median,timings)), timing_ms=timings)
            cases.append(result)
            print(result,flush=True)
            worker.free_tensor(count)
            worker.free_tensor(offset)
    report = dict(complete=True,physical_card=card,layers=LAYERS,tile_rows=ROWS,head_dim=DIM,
                  heads=HEADS,variants=["64_AIV_limit", "all_available_AIVs"],cases=cases)
    Path("gdn-core-width.json").write_text(json.dumps(report,indent=2)+"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
