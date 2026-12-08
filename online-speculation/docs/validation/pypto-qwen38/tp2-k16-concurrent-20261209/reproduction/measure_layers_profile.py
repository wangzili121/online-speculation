"""K16 8K attention with two disjoint paged histories and output views."""

import json
import os
import subprocess
import shutil
from pathlib import Path
from statistics import median
import sys
from time import monotonic_ns

import pypto.language as pl
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from pypto.runtime.distributed_runner import _assemble_chip_callables
import torch

from serving.orthrus.kernels.attention_shape import AttentionShape
from serving.orthrus.kernels.paged_attention import make_paged_attention


LAYERS = 16


def make_program(shape, pages, optimized, width):
    rows = shape.block_size
    attend, _ = make_paged_attention(
        shape, physical_pages=pages, pool_layers=LAYERS, reuse_streaming_scores=optimized)

    @pl.jit.inline
    def one(q: pl.Tensor, k: pl.Tensor, v: pl.Tensor, g: pl.Tensor,
            key_pool: pl.Tensor, value_pool: pl.Tensor,
            table: pl.Tensor[[shape.context // 128], pl.INT32], bias: pl.Tensor,
            result: pl.Tensor, history: pl.Scalar[pl.INT32], layer: pl.Scalar[pl.INT32],
            offset: pl.Scalar[pl.INT32]):
        q_layer = pl.slice(q, [rows, 3072], [offset, 0])
        k_layer = pl.slice(k, [rows, 512], [offset, 0])
        v_layer = pl.slice(v, [rows, 512], [offset, 0])
        gate_layer = pl.slice(g, [rows, 3072], [offset, 0])
        out_layer = pl.slice(result, [rows, 3072], [offset, 0])
        if optimized:
            attend(q_layer, k_layer, v_layer, gate_layer, key_pool, value_pool, table,
                   bias, out_layer, history, width, layer)
        else:
            local = pl.create_tensor([rows, 3072], dtype=pl.BF16)
            attend(q_layer, k_layer, v_layer, gate_layer, key_pool, value_pool, table,
                   bias, local, history, width, layer)
            with pl.spmd(rows // 16 * 24, name_hint="orthrus_store_attention_block"):
                tile = pl.tile.get_block_idx()
                row = tile // 24 * 16
                col = tile % 24 * 128
                out_layer[row:row + 16, col:col + 128] = pl.slice(local, [16, 128], [row, col])

    @pl.jit(auto_scope=False)
    def layers(q: pl.Tensor, k: pl.Tensor, v: pl.Tensor, g: pl.Tensor,
               key_pool: pl.Tensor, value_pool: pl.Tensor,
               table0: pl.Tensor[[shape.context // 128], pl.INT32],
               table1: pl.Tensor[[shape.context // 128], pl.INT32],
               bias0: pl.Tensor, bias1: pl.Tensor,
               result: pl.InOut[pl.Tensor], history: pl.Scalar[pl.INT32]):
        for layer in pl.range(LAYERS):
            with pl.scope():
                one(q, k, v, g, key_pool, value_pool, table0, bias0, result, history, layer, layer * 2 * rows)
                one(q, k, v, g, key_pool, value_pool, table1, bias1, result, history - 13, layer, (layer * 2 + 1) * rows)
        return result

    @pl.jit.host
    def entry(q: pl.Tensor, k: pl.Tensor, v: pl.Tensor, g: pl.Tensor,
              key_pool: pl.Tensor, value_pool: pl.Tensor,
              table0: pl.Tensor[[shape.context // 128], pl.INT32],
              table1: pl.Tensor[[shape.context // 128], pl.INT32], bias0: pl.Tensor, bias1: pl.Tensor,
              result: pl.InOut[pl.Tensor], history: pl.Scalar[pl.INT32]):
        return layers(q, k, v, g, key_pool, value_pool, table0, table1, bias0, bias1, result, history, device=0)

    return entry


def evaluate(width):
    physical_rows = max(width, 16)
    context, pages = 8192, 129
    shape = AttentionShape(block_size=physical_rows, q_heads=12, kv_heads=2, context=context, page_size=128)
    chip_swimlane = int(os.environ.get("BENCH_SWIMLANE", "0"))
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]),
                       enable_chip_swimlane=chip_swimlane)
    rows = LAYERS * 2 * physical_rows
    specs = ((rows, 3072), (rows, 512), (rows, 512), (rows, 3072),
             (LAYERS, 2, pages, 128, 256), (LAYERS, 2, pages, 128, 256), (64,), (64,),
             (1, context), (1, context), (rows, 3072))
    dtypes = [torch.bfloat16] * 6 + [torch.int32, torch.int32, torch.float32, torch.float32, torch.bfloat16]
    meta = [torch.empty(s, dtype=dtype, device="meta") for s, dtype in zip(specs, dtypes, strict=True)]
    programs = {}
    for label, direct in (("reference", False), ("direct", True)):
        entry = make_program(shape, pages, direct, width)
        programs[label] = entry.compile(*meta, 1536, config=config)
        _assemble_chip_callables(programs[label])
    if "--compile-only" in sys.argv or os.environ.get("COMPILE_ONLY") == "1":
        return

    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    inventory = subprocess.check_output(["/usr/local/sbin/npu-smi", "info"], text=True)
    if f"No running processes found in NPU {card} " not in inventory:
        return 75
    rng = torch.Generator().manual_seed(1162)
    values = [torch.randn(size, generator=rng).bfloat16() for size in specs[:6]]
    values.extend((torch.randperm(128, generator=rng, dtype=torch.int32) + 1).chunk(2))
    host_out = torch.empty(specs[-1], dtype=torch.bfloat16).share_memory_()
    samples = []
    with DistributedWorker(list(programs.values()), config=config, persistent=True,
                           inherited_host_tensors=[host_out]) as worker:
        inputs = [worker.alloc_tensor(v.shape, v.dtype, init=v) for v in values]
        output = worker.alloc_tensor(host_out.shape, host_out.dtype)
        profiling = os.environ.get("BENCH_MSPROF") == "1" or chip_swimlane
        histories = (1533, 8192 - width) if profiling else (127, 1017, 1533, 2048-width, 2049-width, 3071, 4096-width, 6144, 8192-width)
        rounds = 4 if profiling else 13
        for history in histories:
            bias = torch.full((2, context), -10000., dtype=torch.float32)
            bias[0, :history + width] = 0
            bias[1, :history + width - 13] = 0
            device_bias = [worker.alloc_tensor(value.shape, value.dtype, init=value) for value in bias.split(1)]
            outputs = {}
            elapsed = {label: [] for label in programs}
            for trial in range(rounds):
                items = list(programs.items())
                for label, program in items if trial % 2 == 0 else items[::-1]:
                    start = monotonic_ns()
                    worker.run(program, *inputs, *device_bias, output, history, config=config)
                    if trial >= 3:
                        elapsed[label].append((monotonic_ns() - start) / 1e3)
                    if trial == rounds - 1:
                        if chip_swimlane:
                            source = Path(program.output_dir)
                            destination = Path("chip-swimlane") / f"history-{history}-{label}"
                            destination.mkdir(parents=True, exist_ok=True)
                            for name in ("dfx_outputs", "report"):
                                if (source / name).is_dir():
                                    shutil.copytree(source / name, destination / name, dirs_exist_ok=True)
                        worker.copy_from(host_out.data_ptr(), output.data_ptr, host_out.nbytes)
                        outputs[label] = host_out.view(LAYERS * 2, physical_rows, 3072)[:, :width].clone()
            reference, reuse = outputs["reference"], outputs["direct"]
            sample = {"history": history, "exact": torch.equal(reference.view(torch.int16), reuse.view(torch.int16)),
                      "max_abs": (reference.float() - reuse.float()).abs().max().item(),
                      "wall_median_us": {label: median(times) for label, times in elapsed.items()},
                      "wall_samples_us": elapsed}
            if not sample["exact"]:
                raise AssertionError(sample)
            samples.append(sample)
            print(sample, flush=True)
            for value in device_bias:
                worker.free_tensor(value)
    return {"card": card, "logical_width": width, "physical_rows": physical_rows, "context": context,
            "layers_per_dispatch": LAYERS, "rounds_per_case": rounds - 3, "results": samples}


if __name__ == "__main__":
    torch.set_num_threads(2)
    results = [evaluate(width) for width in (16,)]
    if all(results):
        path = "attention-k16-c2-8k-profile.json"
        Path(path).write_text(json.dumps(results, indent=2) + "\n")
