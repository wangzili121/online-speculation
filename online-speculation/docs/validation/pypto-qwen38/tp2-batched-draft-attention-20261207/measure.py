"""Compare batched and per-request Orthrus attention dispatch on A2."""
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
from serving.orthrus.kernels.attention_shape import AttentionShape
from serving.orthrus.kernels.paged_attention import _make_fixed_attention, capacity_for, make_paged_attention
import torch

HEAD_DIM = 256
CONTEXT = 1024
PAGE = 128
HEADS = 12
KV_HEADS = 2
LAYERS = 2
PAGES = 256
CAPACITIES = (128, 256, 512, 1024)
BATCHES = (8, 16, 32)
MODES = ("reference", "batched")
SHAPE = AttentionShape(block_size=16, q_heads=HEADS, kv_heads=KV_HEADS,
                       context=CONTEXT, page_size=PAGE)
QUERY_WIDTH = HEADS * HEAD_DIM
KV_WIDTH = KV_HEADS * HEAD_DIM


def reference_program(batch):
    reference, _ = make_paged_attention(SHAPE, physical_pages=PAGES, pool_layers=LAYERS)

    @pl.jit(auto_scope=False)
    def chip(query: pl.Tensor[[batch * 16, QUERY_WIDTH], pl.BF16],
             key: pl.Tensor[[batch * 16, KV_WIDTH], pl.BF16],
             value: pl.Tensor[[batch * 16, KV_WIDTH], pl.BF16],
             gate: pl.Tensor[[batch * 16, QUERY_WIDTH], pl.BF16],
             key_pool: pl.Tensor[[LAYERS * KV_HEADS * PAGES * PAGE, HEAD_DIM], pl.BF16],
             value_pool: pl.Tensor[[LAYERS * KV_HEADS * PAGES * PAGE, HEAD_DIM], pl.BF16],
             tables: pl.Tensor[[batch, CONTEXT // PAGE], pl.INT32],
             biases: pl.Tensor[[batch, CONTEXT], pl.FP32],
             plan: pl.Tensor[[batch, 8], pl.INT32], order: pl.Tensor[[4, batch], pl.INT32],
             counts: pl.Tensor[[4], pl.INT32], output: pl.Out[pl.Tensor[[batch * 8, QUERY_WIDTH], pl.BF16]]):
        for seq in pl.range(batch):
            first = seq * 16
            q = pl.slice(query, [16, QUERY_WIDTH], [first, 0])
            k = pl.slice(key, [16, KV_WIDTH], [first, 0])
            v = pl.slice(value, [16, KV_WIDTH], [first, 0])
            g = pl.slice(gate, [16, QUERY_WIDTH], [first, 0])
            table_row = pl.slice(tables, [1, CONTEXT // PAGE], [seq, 0])
            table: pl.Tensor[[CONTEXT // PAGE], pl.INT32] = pl.reshape(table_row, [CONTEXT // PAGE])
            bias = pl.slice(biases, [1, CONTEXT], [seq, 0])
            past = pl.read(plan, [seq, 1])
            width = pl.read(plan, [seq, 2])
            result = pl.create_tensor([16, QUERY_WIDTH], dtype=pl.BF16)
            reference(q, k, v, g, key_pool, value_pool, table, bias, result, past, width, 1)
            with pl.spmd(24, name_hint="orthrus_store_attention_block"):
                col = pl.tile.get_block_idx() * 128
                output[seq * 8:seq * 8 + 8, col:col + 128] = pl.slice(result, [8, 128], [0, col])

    return host_entry(batch, chip)


def batched_program(batch):
    batched128, batched256, batched512, batched1024 = tuple(
        _make_fixed_attention(SHAPE, physical_pages=PAGES, pool_layers=LAYERS, capacity=cap,
                              skip_full_history_zero=False, batched=True) for cap in CAPACITIES)

    @pl.jit(auto_scope=False)
    def chip(query: pl.Tensor[[batch * 16, QUERY_WIDTH], pl.BF16],
             key: pl.Tensor[[batch * 16, KV_WIDTH], pl.BF16],
             value: pl.Tensor[[batch * 16, KV_WIDTH], pl.BF16],
             gate: pl.Tensor[[batch * 16, QUERY_WIDTH], pl.BF16],
             key_pool: pl.Tensor[[LAYERS * KV_HEADS * PAGES * PAGE, HEAD_DIM], pl.BF16],
             value_pool: pl.Tensor[[LAYERS * KV_HEADS * PAGES * PAGE, HEAD_DIM], pl.BF16],
             tables: pl.Tensor[[batch, CONTEXT // PAGE], pl.INT32],
             biases: pl.Tensor[[batch, CONTEXT], pl.FP32],
             plan: pl.Tensor[[batch, 8], pl.INT32], order: pl.Tensor[[4, batch], pl.INT32],
             counts: pl.Tensor[[4], pl.INT32], output: pl.Out[pl.Tensor[[batch * 8, QUERY_WIDTH], pl.BF16]]):
        zero = pl.create_tensor([PAGE, HEAD_DIM], dtype=pl.BF16)
        with pl.spmd(1, name_hint="orthrus_batched_attention_zero"):
            first = pl.tile.get_block_idx() * PAGE
            zero[first:first + PAGE, 0:HEAD_DIM] = pl.full([PAGE, HEAD_DIM], dtype=pl.BF16, value=0.)
        count = pl.read(counts, [0])
        if count > 0:
            batched128(query, key, value, gate, key_pool, value_pool, tables, biases,
                       plan, order, zero, output, 0, count, 1)
        count = pl.read(counts, [1])
        if count > 0:
            batched256(query, key, value, gate, key_pool, value_pool, tables, biases,
                       plan, order, zero, output, 1, count, 1)
        count = pl.read(counts, [2])
        if count > 0:
            batched512(query, key, value, gate, key_pool, value_pool, tables, biases,
                       plan, order, zero, output, 2, count, 1)
        count = pl.read(counts, [3])
        if count > 0:
            batched1024(query, key, value, gate, key_pool, value_pool, tables, biases,
                       plan, order, zero, output, 3, count, 1)

    return host_entry(batch, chip)


def host_entry(batch, chip):
    @pl.jit.host
    def host(query: pl.Tensor[[batch * 16, QUERY_WIDTH], pl.BF16],
             key: pl.Tensor[[batch * 16, KV_WIDTH], pl.BF16],
             value: pl.Tensor[[batch * 16, KV_WIDTH], pl.BF16],
             gate: pl.Tensor[[batch * 16, QUERY_WIDTH], pl.BF16],
             key_pool: pl.Tensor[[LAYERS * KV_HEADS * PAGES * PAGE, HEAD_DIM], pl.BF16],
             value_pool: pl.Tensor[[LAYERS * KV_HEADS * PAGES * PAGE, HEAD_DIM], pl.BF16],
             tables: pl.Tensor[[batch, CONTEXT // PAGE], pl.INT32],
             biases: pl.Tensor[[batch, CONTEXT], pl.FP32],
             plan: pl.Tensor[[batch, 8], pl.INT32], order: pl.Tensor[[4, batch], pl.INT32],
             counts: pl.Tensor[[4], pl.INT32], output: pl.Out[pl.Tensor[[batch * 8, QUERY_WIDTH], pl.BF16]]):
        chip(query, key, value, gate, key_pool, value_pool, tables, biases, plan, order, counts, output, device=0)

    return host


def metadata(batch, histories, active, seed):
    generator = torch.Generator().manual_seed(seed)
    pool = torch.randperm(PAGES - 1, generator=generator).add_(1)
    tables = torch.zeros((batch, CONTEXT // PAGE), dtype=torch.int32)
    biases = torch.full((batch, CONTEXT), -10000., dtype=torch.float32)
    plan = torch.zeros((batch, 8), dtype=torch.int32)
    buckets = [[] for _ in CAPACITIES]
    for index in range(batch):
        past = histories[index % len(histories)] if index < active else 0
        width = min(8, CONTEXT - past) if index < active else 1
        plan[index, 1:3] = torch.tensor([past, width])
        pages = (past + PAGE - 1) // PAGE
        if pages:
            tables[index, :pages] = pool[index * 7:index * 7 + pages]
        biases[index, :past + width] = 0
        buckets[CAPACITIES.index(capacity_for(past + width))].append(index)
    order = torch.zeros((4, batch), dtype=torch.int32)
    for bucket, rows in enumerate(buckets):
        order[bucket, :len(rows)] = torch.tensor(rows, dtype=torch.int32)
    counts = torch.tensor([len(rows) for rows in buckets], dtype=torch.int32)
    return tables, biases, plan, order, counts


def main():
    torch.set_num_threads(2)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    bf16, f32, i32 = torch.bfloat16, torch.float32, torch.int32
    pool_shape = (LAYERS * KV_HEADS * PAGES * PAGE, HEAD_DIM)
    weights = {}
    programs = {}
    outputs = {b: (b * 8, QUERY_WIDTH) for b in BATCHES}
    for b in BATCHES:
        weights[b] = ((b * 16, QUERY_WIDTH), (b * 16, KV_WIDTH), (b * 16, KV_WIDTH), (b * 16, QUERY_WIDTH))
        specs = ([(shape, bf16) for shape in (*weights[b], pool_shape, pool_shape)] +
                 [((b, 8), i32), ((b, CONTEXT), f32), ((b, 8), i32), ((4, b), i32), ((4,), i32), (outputs[b], bf16)])
        args = [torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in specs]
        for mode in MODES:
            print("Compiling", b, mode, flush=True)
            factory = batched_program if mode == "batched" else reference_program
            compiled = factory(b).compile(*args, config=config)
            _assemble_chip_callables(compiled)
            programs[b, mode] = compiled
    if "--compile-only" in sys.argv:
        return

    host = {b: torch.empty(outputs[b], dtype=bf16).share_memory_() for b in BATCHES}
    generator = torch.Generator().manual_seed(57183)
    rng = lambda shape: (torch.randn(shape, generator=generator) * 0.6).bfloat16()
    pools = [rng(pool_shape), rng(pool_shape)]
    report = {"source": Path("source-sha").read_text().strip(), "card": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
              "checks": [], "complete": False}
    with DistributedWorker(list(programs.values()), config=config, persistent=True,
                           inherited_host_tensors=list(host.values())) as worker:
        shared = [worker.alloc_tensor(p.shape, p.dtype, init=p) for p in pools]
        for b in BATCHES:
            inputs = [worker.alloc_tensor(s, bf16, init=rng(s)) for s in weights[b]]
            for profile, active, histories in (
                ("mixed", b, (0, 120, 125, 249, 251, 504, 509, 1021)),
                ("refill", b - 3, (254, 300, 318, 370, 437, 489, 550, 603)),
                ("same_length", b, (449,)),
            ):
                info = metadata(b, histories, active, 23 + b)
                device = [worker.alloc_tensor(x.shape, x.dtype, init=x) for x in info]
                out = {mode: worker.alloc_tensor(outputs[b], bf16,
                       init=torch.full(outputs[b], float("nan"), dtype=bf16)) for mode in MODES}
                times = {mode: [] for mode in MODES}
                for trial in range(10):
                    for mode in (MODES if trial % 2 == 0 else MODES[::-1]):
                        start = monotonic_ns()
                        worker.run(programs[b, mode], *inputs, *shared, *device, out[mode], config=config)
                        if trial >= 2:
                            times[mode].append((monotonic_ns() - start) / 1e3)
                result = {}
                for mode in MODES:
                    worker.copy_from(host[b].data_ptr(), out[mode].data_ptr, host[b].nbytes)
                    result[mode] = host[b].clone()
                changed = result["reference"].view(i32) != result["batched"].view(i32)
                row = {"batch": b, "active": active, "profile": profile,
                       "length_buckets": info[-1].tolist(), "different_words": int(changed.count_nonzero()),
                       "finite": all(bool(torch.isfinite(value).all()) for value in result.values()),
                       "median_us": {k: median(v) for k, v in times.items()}, "samples_us": times}
                report["checks"].append(row)
                print(row, flush=True)
                for tensor in (*device, *out.values()):
                    worker.free_tensor(tensor)
            for tensor in inputs:
                worker.free_tensor(tensor)
    report["complete"] = True
    Path("projections.json").write_text(json.dumps(report, indent=2) + "\n")
    assert all(row["different_words"] == 0 and row["finite"] for row in report["checks"])


if __name__ == "__main__":
    main()
