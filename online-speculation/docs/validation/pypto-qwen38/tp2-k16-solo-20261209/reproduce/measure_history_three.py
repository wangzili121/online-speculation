"""Compare split-history scheduling and GQA KV reuse for a K16 draft."""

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


def make_program(shape, pages, paired_heads, partition_workers):
    rows = shape.block_size
    attend, _ = make_paged_attention(
        shape, physical_pages=pages, pool_layers=LAYERS, reuse_streaming_scores=True,
        paired_heads=paired_heads, partition_workers=partition_workers)

    @pl.jit(auto_scope=False)
    def layers(q: pl.Tensor, k: pl.Tensor, v: pl.Tensor, g: pl.Tensor,
               key_pool: pl.Tensor, value_pool: pl.Tensor,
               table: pl.Tensor[[shape.context // 128], pl.INT32], bias: pl.Tensor,
               result: pl.InOut[pl.Tensor], history: pl.Scalar[pl.INT32], width: pl.Scalar[pl.INT32]):
        for layer in pl.range(LAYERS):
            with pl.scope():
                offset = layer * rows
                q_layer = pl.slice(q, [rows, 3072], [offset, 0])
                k_layer = pl.slice(k, [rows, 512], [offset, 0])
                v_layer = pl.slice(v, [rows, 512], [offset, 0])
                gate_layer = pl.slice(g, [rows, 3072], [offset, 0])
                out_layer = pl.slice(result, [rows, 3072], [offset, 0])
                attend(q_layer, k_layer, v_layer, gate_layer, key_pool, value_pool, table,
                       bias, out_layer, history, width, layer)
        return result

    @pl.jit.host
    def entry(q: pl.Tensor, k: pl.Tensor, v: pl.Tensor, g: pl.Tensor,
              key_pool: pl.Tensor, value_pool: pl.Tensor,
              table: pl.Tensor[[shape.context // 128], pl.INT32], bias: pl.Tensor,
              result: pl.InOut[pl.Tensor], history: pl.Scalar[pl.INT32], width: pl.Scalar[pl.INT32]):
        return layers(q, k, v, g, key_pool, value_pool, table, bias, result, history, width, device=0)

    return entry


def evaluate(width):
    physical_rows = max(width, 16)
    context, pages = 8192, 65
    shape = AttentionShape(block_size=physical_rows, q_heads=12, kv_heads=2, context=context, page_size=128)
    capture = os.getenv("K16_HISTORY_CHIP_PROFILE", "0") == "1"
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]),
                       enable_chip_swimlane=int(capture))
    rows = LAYERS * physical_rows
    specs = ((rows, 3072), (rows, 512), (rows, 512), (rows, 3072),
             (LAYERS, 2, pages, 128, 256), (LAYERS, 2, pages, 128, 256), (64,),
             (1, context), (rows, 3072))
    dtypes = [torch.bfloat16] * 6 + [torch.int32, torch.float32, torch.bfloat16]
    meta = [torch.empty(s, dtype=dtype, device="meta") for s, dtype in zip(specs, dtypes, strict=True)]
    programs = {}
    compile_errors = {}
    for label, fast in (("reference", False), ("paired_heads", True), ("three_heads", 3)):
        entry = make_program(shape, pages, fast, 48)
        try:
            compiled = entry.compile(*meta, 1536, width, config=config)
            _assemble_chip_callables(compiled)
        except Exception as error:
            if label == "reference":
                raise
            compile_errors[label] = str(error)
            print("compile error", label, str(error), flush=True)
        else:
            programs[label] = compiled
    if "--compile-only" in sys.argv or os.environ.get("COMPILE_ONLY") == "1":
        return

    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    inventory = subprocess.check_output(["/usr/local/sbin/npu-smi", "info"], text=True)
    if f"No running processes found in NPU {card} " not in inventory:
        return 75
    rng = torch.Generator().manual_seed(1162)
    values = [torch.randn(size, generator=rng).bfloat16() for size in specs[:6]]
    values.append(torch.randperm(64, generator=rng, dtype=torch.int32) + 1)
    host_out = torch.empty(specs[-1], dtype=torch.bfloat16).share_memory_()
    samples = []
    with DistributedWorker(list(programs.values()), config=config, persistent=True,
                           inherited_host_tensors=[host_out]) as worker:
        inputs = [worker.alloc_tensor(v.shape, v.dtype, init=v) for v in values]
        output = worker.alloc_tensor(host_out.shape, host_out.dtype)
        cases = ((8176, 16),) if capture else (
            (1024, 16), (1533, 16), (2032, 16), (2033, 16),
            (3071, 16), (4095, 1), (4095, 5), (6144, 15), (8176, 16), (8188, 4), (8191, 1))
        repetitions = 4 if capture else 13
        for history, local_width in cases:
            bias = torch.full((1, context), -10000., dtype=torch.float32)
            bias[:, :history + local_width] = 0
            device_bias = worker.alloc_tensor(bias.shape, bias.dtype, init=bias)
            outputs = {}
            elapsed = {label: [] for label in programs}
            for trial in range(repetitions):
                items = list(programs.items())
                for label, program in items if trial % 2 == 0 else items[::-1]:
                    start = monotonic_ns()
                    worker.run(program, *inputs, device_bias, output, history, local_width, config=config)
                    if trial >= 3:
                        elapsed[label].append((monotonic_ns() - start) / 1e3)
                    if trial == repetitions - 1:
                        if capture:
                            source = Path(program.output_dir) / "dfx_outputs"
                            if source.is_dir():
                                target = Path("history-chip-profile") / label / "dfx_outputs"
                                shutil.copytree(source, target, dirs_exist_ok=True)
                        worker.copy_from(host_out.data_ptr(), output.data_ptr, host_out.nbytes)
                        outputs[label] = host_out.view(LAYERS, physical_rows, 3072)[:, :local_width].clone()
            reference = outputs["reference"]
            exact = {label: torch.equal(reference.view(torch.int16), value.view(torch.int16))
                     for label, value in outputs.items()}
            sample = {"history": history, "visible_block_rows": local_width, "exact": exact,
                      "wall_median_us": {label: median(times) for label, times in elapsed.items()},
                      "wall_samples_us": elapsed}
            samples.append(sample)
            print(sample, flush=True)
            worker.free_tensor(device_bias)
    return {"card": card, "logical_width": width, "physical_rows": physical_rows, "context": context,
            "layers_per_dispatch": LAYERS, "rounds_per_case": repetitions - 3, "chip_profile": capture, "compile_errors": compile_errors, "results": samples}


if __name__ == "__main__":
    torch.set_num_threads(2)
    results = [evaluate(width) for width in (16,)]
    if all(results):
        Path("k16-history-three-heads-profile.json" if results[0]["chip_profile"] else "k16-history-three-heads.json").write_text(json.dumps(results, indent=2) + "\n")
