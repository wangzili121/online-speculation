"""Check repeated M256 two-rank reduction and the independent BF16 residual rounding."""

import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import pypto.language as pl
import pypto.language.distributed as pld
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig, StackedDeviceTensor
from pypto.runtime.distributed_runner import _assemble_chip_callables
import torch

from baseline import reduce_draft
from candidate import make_grouped_reduce
from serving.model import tp_finish

ROWS = 256
HIDDEN = 5120
COLS = 16 * 64


def make_program(grouped):
    cols = COLS if grouped else 1
    reduce_grouped = make_grouped_reduce(ROWS, 64)

    @pl.jit(auto_scope=False)
    def chip(partial: pl.Tensor[[ROWS, HIDDEN], pl.FP32], skip: pl.Tensor[[ROWS, HIDDEN], pl.BF16],
             out: pl.Out[pl.Tensor[[ROWS, HIDDEN], pl.BF16]],
             window: pld.DistributedTensor[[ROWS, HIDDEN], pl.FP32],
             signal: pld.DistributedTensor[[2, cols], pl.INT32], rank: pl.Scalar[pl.INT32]):
        left = pl.create_tensor([ROWS, HIDDEN], dtype=pl.BF16)
        right = pl.create_tensor([ROWS, HIDDEN], dtype=pl.BF16)
        for i in pl.range(64):
            if i == 0:
                if grouped:
                    reduce_grouped(partial, window, signal, skip, left, rank, 1)
                else:
                    reduce_draft(partial, window, signal, left, skip, rank, 1)
            else:
                if grouped:
                    reduce_grouped(partial, window, signal, right, left, rank, i * 2 + 1)
                else:
                    reduce_draft(partial, window, signal, left, right, rank, i * 2 + 1)
            if i == 63:
                if grouped:
                    reduce_grouped(partial, window, signal, left, out, rank, 128)
                else:
                    reduce_draft(partial, window, signal, out, left, rank, 128)
            else:
                if grouped:
                    reduce_grouped(partial, window, signal, left, right, rank, i * 2 + 2)
                else:
                    reduce_draft(partial, window, signal, right, left, rank, i * 2 + 2)
        if not grouped:
            tp_finish(signal, rank, 128)
        return out

    @pl.jit.host
    def host(partial: pl.Tensor[[2, ROWS, HIDDEN], pl.FP32], skip: pl.Tensor[[2, ROWS, HIDDEN], pl.BF16],
             out: pl.Out[pl.Tensor[[2, ROWS, HIDDEN], pl.BF16]]):
        window_storage = pld.alloc_window_buffer([ROWS, HIDDEN], dtype=pl.FP32)
        signals = pld.alloc_window_buffer([2, cols], dtype=pl.INT32)
        for rank in pl.range(2):
            window = pld.window(window_storage, [ROWS, HIDDEN], dtype=pl.FP32)
            signal = pld.window(signals, [2, cols], dtype=pl.INT32)
            chip(partial[rank], skip[rank], out[rank], window, signal, rank, device=rank)

    return host


def main():
    torch.set_num_threads(2)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0, 1]))
    specs = [(2, ROWS, HIDDEN), (2, ROWS, HIDDEN), (2, ROWS, HIDDEN)]
    dtypes = [torch.float32, torch.bfloat16, torch.bfloat16]
    meta = [torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in zip(specs, dtypes, strict=True)]
    programs = [make_program(grouped).compile(*meta, config=config) for grouped in (False, True)]
    for program in programs:
        _assemble_chip_callables(program)
    if "--compile-only" in sys.argv:
        return
    generator = torch.Generator().manual_seed(38256)
    partial = torch.randn(specs[0], generator=generator) * 0.125
    skip = torch.randn(specs[1], generator=generator).bfloat16()
    output = [torch.empty(specs[2], dtype=dtypes[2]).share_memory_() for _ in programs]
    handles = []
    with DistributedWorker(programs, config=config, persistent=True, inherited_host_tensors=output) as worker:
        for kind, (shape, dtype) in enumerate(zip(specs, dtypes, strict=True)):
            parts = (partial, skip, None)[kind]
            shards = tuple(worker.alloc_tensor(shape[1:], dtype, init=parts[i] if parts is not None else None,
                                               worker_id=i) for i in (0, 1))
            handles.append(StackedDeviceTensor(shards, shape, (0, 1)))
        result = []
        inc = (partial[0] + partial[1]).bfloat16().float()
        expected = skip.clone()
        for i in range(128):
            expected = (expected.float() + inc).bfloat16()
        for trial in range(10):
            for offset in range(2):
                mode = (trial + offset) % 2
                begin = perf_counter_ns()
                worker.run(programs[mode], *handles, config=config)
                execution_ms = (perf_counter_ns() - begin) / 1e6
                for rank in (0, 1):
                    host = output[mode][rank]
                    worker.copy_from(host.data_ptr(), handles[-1].shards[rank].data_ptr,
                                     host.nbytes, worker_id=rank)
                error = (output[mode].float() - expected.float()).abs().max().item()
                assert torch.equal(output[mode], expected), (mode, trial, error)
                if trial >= 2:
                    result.append({"mode": ("whole-window","64-groups")[mode],
                                   "trial":trial,"execution_ms":execution_ms,"max_abs":error})
        print({key: median(r["execution_ms"] for r in result if r["mode"] == key)
               for key in ("whole-window","64-groups")}, flush=True)
        Path("draft-m256-grouped-tp.json").write_text(json.dumps(
            {"cards":os.environ["ASCEND_RT_VISIBLE_DEVICES"],"shape":[2, ROWS, HIDDEN],
             "rounds":128,"samples":result,"complete":True},indent=2)+"\n")


if __name__ == "__main__":
    main()
