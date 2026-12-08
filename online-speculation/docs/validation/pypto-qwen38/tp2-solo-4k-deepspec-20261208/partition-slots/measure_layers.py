"""Measure removal of the single-request attention output copy."""

import json
import os
import subprocess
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
from serving.orthrus.kernels.paged_attention import make_streaming_paged_attention


LAYERS = 16


def make_program(shape, pages, slots, width):
    rows = shape.block_size
    attend, _ = make_streaming_paged_attention(
        shape, physical_pages=pages, pool_layers=LAYERS, one_pass=True,
        partition_tokens=1024, split_slots=slots)

    @pl.jit(auto_scope=False)
    def layers(q: pl.Tensor, k: pl.Tensor, v: pl.Tensor, g: pl.Tensor,
               key_pool: pl.Tensor, value_pool: pl.Tensor,
               table: pl.Tensor[[shape.context // 128], pl.INT32], bias: pl.Tensor,
               result: pl.InOut[pl.Tensor], history: pl.Scalar[pl.INT32]):
        for layer in pl.range(LAYERS):
            with pl.scope():
                offset = layer * rows
                q_layer = pl.slice(q, [rows, 3072], [offset, 0])
                k_layer = pl.slice(k, [rows, 512], [offset, 0])
                v_layer = pl.slice(v, [rows, 512], [offset, 0])
                gate_layer = pl.slice(g, [rows, 3072], [offset, 0])
                out_layer = pl.slice(result, [rows, 3072], [offset, 0])
                attend(q_layer, k_layer, v_layer, gate_layer, key_pool, value_pool,
                       table, bias, out_layer, history, width, layer)
        return result

    @pl.jit.host
    def entry(q: pl.Tensor, k: pl.Tensor, v: pl.Tensor, g: pl.Tensor,
              key_pool: pl.Tensor, value_pool: pl.Tensor,
              table: pl.Tensor[[shape.context // 128], pl.INT32], bias: pl.Tensor,
              result: pl.InOut[pl.Tensor], history: pl.Scalar[pl.INT32]):
        return layers(q, k, v, g, key_pool, value_pool, table, bias, result, history, device=0)

    return entry


def evaluate(width):
    physical_rows = max(width, 16)
    context, pages = 4096, 33
    shape = AttentionShape(block_size=physical_rows, q_heads=12, kv_heads=2, context=context, page_size=128)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    rows = LAYERS * physical_rows
    specs = ((rows, 3072), (rows, 512), (rows, 512), (rows, 3072),
             (LAYERS, 2, pages, 128, 256), (LAYERS, 2, pages, 128, 256), (32,),
             (1, context), (rows, 3072))
    dtypes = [torch.bfloat16] * 6 + [torch.int32, torch.float32, torch.bfloat16]
    meta = [torch.empty(s, dtype=dtype, device="meta") for s, dtype in zip(specs, dtypes, strict=True)]
    programs = {}
    for label, slots in (("reference", 2), ("single_slot", 1), ("triple_slot", 3)):
        entry = make_program(shape, pages, slots, width)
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
    values.append(torch.randperm(32, generator=rng, dtype=torch.int32) + 1)
    host_out = torch.empty(specs[-1], dtype=torch.bfloat16).share_memory_()
    samples = []
    with DistributedWorker(list(programs.values()), config=config, persistent=True,
                           inherited_host_tensors=[host_out]) as worker:
        inputs = [worker.alloc_tensor(v.shape, v.dtype, init=v) for v in values]
        output = worker.alloc_tensor(host_out.shape, host_out.dtype)
        for history in (2049 - width, 2600, 3071, 3500, 4096 - width):
            bias = torch.full((1, context), -10000., dtype=torch.float32)
            bias[:, :history + width] = 0
            device_bias = worker.alloc_tensor(bias.shape, bias.dtype, init=bias)
            outputs = {}
            elapsed = {label: [] for label in programs}
            for trial in range(13):
                items = list(programs.items())
                for label, program in items if trial % 2 == 0 else items[::-1]:
                    start = monotonic_ns()
                    worker.run(program, *inputs, device_bias, output, history, config=config)
                    if trial >= 3:
                        elapsed[label].append((monotonic_ns() - start) / 1e3)
                    if trial == 12:
                        worker.copy_from(host_out.data_ptr(), output.data_ptr, host_out.nbytes)
                        outputs[label] = host_out.view(LAYERS, physical_rows, 3072)[:, :width].clone()
            reference = outputs["reference"]
            reuse = outputs["single_slot"]
            sample = {"history": history, "exact": torch.equal(reference.view(torch.int16), reuse.view(torch.int16)),
                      "max_abs": (reference.float() - reuse.float()).abs().max().item(),
                      "wall_median_us": {label: median(times) for label, times in elapsed.items()},
                      "wall_samples_us": elapsed}
            sample["triple_exact"] = torch.equal(reference.view(torch.int16), outputs["triple_slot"].view(torch.int16))
            if not (sample["exact"] and sample["triple_exact"]):
                raise AssertionError(sample)
            samples.append(sample)
            print(sample, flush=True)
            worker.free_tensor(device_bias)
    return {"card": card, "logical_width": width, "physical_rows": physical_rows, "context": context,
            "layers_per_dispatch": LAYERS, "rounds_per_case": 10, "results": samples}


if __name__ == "__main__":
    torch.set_num_threads(2)
    results = [evaluate(width) for width in (8, 16, 32)]
    if all(results):
        Path("partition-slots.json").write_text(json.dumps(results, indent=2) + "\n")
