"""Measure draft-local BF16 projection grouping and storage with independent banks."""

import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from time import perf_counter_ns

import pypto.language as pl
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from pypto.runtime.distributed_runner import _assemble_chip_callables
from serving.model import MAX_MIXED_LAUNCH_BLOCKS, linear_bf16_m16
from serving.weight import pack_nz_matrix
import torch


M, K, PANEL, KTILE = 16, 5120, 128, 512
CASES = {"gdn_qkv_z": (48, (5120, 3072)), "full_q_k_v": (16, (6144, 512, 512))}
MODES = ("split-nd", "fused-nd", "fused-nz")


def make_program(layers, splits, mode):
    width = sum(splits)
    cores = min(width // PANEL, MAX_MIXED_LAUNCH_BLOCKS)
    first, second = splits[:2]
    third = width - first - second

    if mode == "split-nd":
        tail = max(third, 512)

        @pl.jit(auto_scope=False)
        def split(x: pl.Tensor[[layers * M, K], pl.BF16], bank: pl.Tensor[[layers * width, K], pl.BF16],
                  y0: pl.InOut[pl.Tensor[[layers * M, first], pl.BF16]],
                  y1: pl.InOut[pl.Tensor[[layers * M, second], pl.BF16]],
                  y2: pl.InOut[pl.Tensor[[layers * M, tail], pl.BF16]]):
            for layer in pl.range(layers):
                with pl.scope():
                    source = pl.slice(x, [M, K], [layer * M, 0])
                    w0 = pl.slice(bank, [first, K], [layer * width, 0])
                    w1 = pl.slice(bank, [second, K], [layer * width + first, 0])
                    dest0 = pl.slice(y0, [M, first], [layer * M, 0])
                    dest1 = pl.slice(y1, [M, second], [layer * M, 0])
                    linear_bf16_m16(source, w0, dest0, True)
                    linear_bf16_m16(source, w1, dest1, True)
                    if third > 0:
                        w2 = pl.slice(bank, [tail, K], [layer * width + width - tail, 0])
                        dest2 = pl.slice(y2, [M, tail], [layer * M, 0])
                        linear_bf16_m16(source, w2, dest2, True)
            return y0, y1, y2

        @pl.jit.host
        def split_entry(x: pl.Tensor, weight: pl.Tensor, y0: pl.InOut[pl.Tensor],
                        y1: pl.InOut[pl.Tensor], y2: pl.InOut[pl.Tensor]):
            split(x, weight, y0, y1, y2, device=0)

        return split_entry

    if mode == "fused-nz":
        @pl.jit(auto_scope=False)
        def model(x: pl.Tensor[[layers * M, K], pl.BF16], bank: pl.Tensor[[layers, width, K], pl.BF16, pl.NZ],
                  output: pl.InOut[pl.Tensor[[layers * M, width], pl.BF16]]):
            for layer in pl.range(layers):
                with pl.scope():
                    source = pl.slice(x, [M, K], [layer * M, 0])
                    dest = pl.slice(output, [M, width], [layer * M, 0])
                    weight = pl.slice(bank, [1, width, K], [layer, 0, 0])
                    with pl.spmd(cores, name_hint="orthrus_fused_draft_input_nz"):
                        for task in pl.range(pl.tile.get_block_idx(), width // PANEL, cores):
                            col = task * PANEL
                            acc = pl.create_tensor([1, M, PANEL], dtype=pl.FP32)
                            for k in pl.pipeline(0, K // KTILE, stage=2):
                                x_tile = pl.slice(source, [M, KTILE], [0, k * KTILE])
                                w_tile = pl.slice(weight, [1, PANEL, KTILE], [0, col, k * KTILE])
                                acc = pl.matmul_acc(acc, x_tile, w_tile, b_trans=True, init_cond=k == 0)
                            dest[0:M, col:col + PANEL] = pl.cast(pl.reshape(acc, [M, PANEL]), pl.BF16, mode="rint")
            return output
    else:
        @pl.jit(auto_scope=False)
        def model(x: pl.Tensor[[layers * M, K], pl.BF16], bank: pl.Tensor[[layers * width, K], pl.BF16],
                  output: pl.InOut[pl.Tensor[[layers * M, width], pl.BF16]]):
            for layer in pl.range(layers):
                with pl.scope():
                    source = pl.slice(x, [M, K], [layer * M, 0])
                    dest = pl.slice(output, [M, width], [layer * M, 0])
                    weights = pl.slice(bank, [width, K], [layer * width, 0])
                    linear_bf16_m16(source, weights, dest, True)
            return output

    @pl.jit.host
    def entry(x: pl.Tensor, weight: pl.Tensor, out: pl.InOut[pl.Tensor]):
        model(x, weight, out, device=0)

    return entry


def main():
    torch.manual_seed(5960)
    torch.set_num_threads(4)
    cfg = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    programs = {}
    host = {}
    for name, (layers, splits) in CASES.items():
        width = sum(splits)
        x = torch.empty((layers * M, K), dtype=torch.bfloat16, device="meta")
        for mode in MODES:
            cols = (splits[0], splits[1], splits[2] if len(splits) == 3 else 512) if mode == "split-nd" else (width,)
            outputs = [torch.empty((layers * M, n), dtype=torch.bfloat16, device="meta") for n in cols]
            host[name, mode] = [torch.empty(y.shape, dtype=y.dtype).share_memory_() for y in outputs]
            shape = (layers, width, K) if mode == "fused-nz" else (layers * width, K)
            w = torch.empty(shape, dtype=torch.bfloat16, device="meta")
            program = make_program(layers, splits, mode).compile(x, w, *outputs, config=cfg)
            _assemble_chip_callables(program)
            programs[name, mode] = program
    if os.environ["COMPILE_ONLY"] == "1":
        print("Compiled", len(programs), flush=True)
        return 0
    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    inventory = subprocess.check_output(["/usr/local/sbin/npu-smi", "info"], text=True)
    if card not in re.findall(r"No running processes found in NPU (\d+)", inventory):
        return 75
    report = dict(complete=False, card=card, M=M, K=K, panel=PANEL, k_tile=KTILE, prefetch=2, cases={})
    with DistributedWorker(list(programs.values()), config=cfg, persistent=True,
                           inherited_host_tensors=[item for group in host.values() for item in group]) as worker:
        for name, (layers, splits) in CASES.items():
            width = sum(splits)
            x = torch.randn((layers * M, K), dtype=torch.bfloat16).mul_(.125)
            source = worker.alloc_tensor(x.shape, x.dtype, init=x)
            split_outputs = [worker.alloc_tensor(y.shape, y.dtype) for y in host[name, "split-nd"]]
            result = host[name, "fused-nd"][0]
            output = worker.alloc_tensor(result.shape, result.dtype)
            nd = worker.alloc_tensor((layers * width, K), x.dtype)
            nz = worker.alloc_tensor((layers, width, K), x.dtype)
            for layer in range(layers):
                weight = torch.randn((width, K), dtype=x.dtype).mul_(.02)
                packed = pack_nz_matrix(weight)
                offset = layer * weight.nbytes
                worker.copy_to(nd.data_ptr, weight.data_ptr(), weight.nbytes, dst_offset=offset)
                worker.copy_to(nz.data_ptr, packed.data_ptr(), packed.nbytes, dst_offset=offset)

            def run(mode):
                started = perf_counter_ns()
                destinations = split_outputs if mode == "split-nd" else [output]
                worker.run(programs[name, mode], source, nz if mode == "fused-nz" else nd, *destinations, config=cfg)
                return (perf_counter_ns() - started) * 1e-6

            reference = None
            for mode in MODES:
                run(mode)
                run(mode)
                destinations = split_outputs if mode == "split-nd" else [output]
                for tensor, device in zip(host[name, mode], destinations, strict=True):
                    worker.copy_from(tensor.data_ptr(), device.data_ptr, tensor.nbytes)
                if mode == "split-nd":
                    reference = torch.cat(host[name, mode][:len(splits)], dim=1)
                    assert int(torch.count_nonzero(reference)) > reference.numel() // 2
                else:
                    assert host[name, mode][0].view(torch.int16).equal(reference.view(torch.int16)), (name, mode)
            timings = {mode: [] for mode in MODES}
            for trial in range(12):
                for mode in MODES[trial % 3:] + MODES[:trial % 3]:
                    timings[mode].append(run(mode))
            report["cases"][name] = dict(layers=layers, projection_widths=splits, dtype="BF16", acc_dtype="FP32",
                exact_elements=reference.numel(), by_mode={mode: dict(median_ms=median(values), samples_ms=values)
                                                           for mode, values in timings.items()})
            print(name, {mode: median(values) for mode, values in timings.items()}, flush=True)
            for tensor in (source, output, nd, nz, *split_outputs):
                worker.free_tensor(tensor)
    report["complete"] = True
    Path("input-projection-nz.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
