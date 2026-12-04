"""Benchmark the two K8 draft-attention dispatches with identical resident inputs."""
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import pypto.language as pl
import torch
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig

from serving.orthrus.kernels.attention_shape import AttentionShape
from serving.orthrus.kernels.paged_attention import make_batched_paged_attention, make_paged_attention


CONTEXT = 1024
POOL = 64
HEADS = 12
DIM = 256
BLOCK = 8
COMPUTE = 16


def entry(batch, batched):
    shape = AttentionShape(block_size=COMPUTE, q_heads=HEADS, kv_heads=2, page_size=128,
                           query_tile=COMPUTE, context=CONTEXT)
    if batched:
        fn = make_batched_paged_attention(shape, physical_pages=POOL, pool_layers=1, batch_size=batch)
    else:
        fn, _ = make_paged_attention(shape, physical_pages=POOL, pool_layers=1)
    rows = batch * COMPUTE

    if batched:
        @pl.jit
        def chip(q: pl.Tensor[[rows, 3072], pl.BF16], k: pl.Tensor[[rows, 512], pl.BF16],
                 v: pl.Tensor[[rows, 512], pl.BF16], gate: pl.Tensor[[rows, 3072], pl.BF16],
                 keys: pl.Tensor[[1, 2, POOL, 128, 256], pl.BF16],
                 values: pl.Tensor[[1, 2, POOL, 128, 256], pl.BF16],
                 table: pl.Tensor[[batch, 8], pl.INT32], bias: pl.Tensor[[batch, CONTEXT], pl.FP32],
                 plan: pl.Tensor[[batch, 8], pl.INT32], out: pl.Out[pl.Tensor[[batch * BLOCK, 3072], pl.BF16]]):
            fn(q, k, v, gate, keys, values, table, bias, plan, out, 0)
    else:
        @pl.jit
        def chip(q: pl.Tensor[[rows, 3072], pl.BF16], k: pl.Tensor[[rows, 512], pl.BF16],
                 v: pl.Tensor[[rows, 512], pl.BF16], gate: pl.Tensor[[rows, 3072], pl.BF16],
                 keys: pl.Tensor[[1, 2, POOL, 128, 256], pl.BF16],
                 values: pl.Tensor[[1, 2, POOL, 128, 256], pl.BF16],
                 table: pl.Tensor[[batch, 8], pl.INT32], bias: pl.Tensor[[batch, CONTEXT], pl.FP32],
                 plan: pl.Tensor[[batch, 8], pl.INT32], out: pl.Out[pl.Tensor[[batch * BLOCK, 3072], pl.BF16]]):
            for seq in pl.range(batch):
                row = seq * COMPUTE
                past = pl.cast(pl.read(plan, [seq, 1]), pl.INDEX)
                width = pl.cast(pl.read(plan, [seq, 2]), pl.INDEX)
                local = pl.create_tensor([COMPUTE, 3072], dtype=pl.BF16)
                local_query = pl.slice(q, [COMPUTE, 3072], [row, 0])
                local_key = pl.slice(k, [COMPUTE, 512], [row, 0])
                local_value = pl.slice(v, [COMPUTE, 512], [row, 0])
                local_gate = pl.slice(gate, [COMPUTE, 3072], [row, 0])
                table_row = pl.slice(table, [1, 8], [seq, 0])
                local_table: pl.Tensor[[8], pl.INT32] = pl.reshape(table_row, [8])
                local_bias = pl.slice(bias, [1, CONTEXT], [seq, 0])
                fn(local_query, local_key, local_value, local_gate, keys, values,
                   local_table, local_bias, local, past, width, 0)
                with pl.spmd(24, name_hint="copy_reference_attention"):
                    col = pl.tile.get_block_idx() * 128
                    out[seq * BLOCK:(seq + 1) * BLOCK, col:col + 128] = pl.slice(local, [BLOCK, 128], [0, col])

    @pl.jit.host
    def launch(q: pl.Tensor[[rows, 3072], pl.BF16], k: pl.Tensor[[rows, 512], pl.BF16],
               v: pl.Tensor[[rows, 512], pl.BF16], gate: pl.Tensor[[rows, 3072], pl.BF16],
               keys: pl.Tensor[[1, 2, POOL, 128, 256], pl.BF16],
               values: pl.Tensor[[1, 2, POOL, 128, 256], pl.BF16],
               table: pl.Tensor[[batch, 8], pl.INT32], bias: pl.Tensor[[batch, CONTEXT], pl.FP32],
               plan: pl.Tensor[[batch, 8], pl.INT32], out: pl.Out[pl.Tensor[[batch * BLOCK, 3072], pl.BF16]]):
        chip(q, k, v, gate, keys, values, table, bias, plan, out, device=0)

    return launch


def input_tensors(histories, generator):
    batch = len(histories)

    def tensor(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, generator=generator).mul_(0.25)

    batch_rows = batch * COMPUTE
    q, gate = (tensor(batch_rows, HEADS * DIM) for _ in range(2))
    k, v = (tensor(batch_rows, 2 * DIM) for _ in range(2))
    keys, values = (tensor(1, 2, POOL, 128, DIM) for _ in range(2))
    table = torch.randperm(POOL, generator=generator).reshape(8, 8)[:batch].to(torch.int32).contiguous()
    bias = torch.full((batch, CONTEXT), -10000., dtype=torch.float32)
    plan = torch.zeros(batch, 8, dtype=torch.int32)
    for seq, history in enumerate(histories):
        bias[seq, :history + BLOCK] = 0
        plan[seq, 1:3] = torch.tensor([history, BLOCK])
    return [q, k, v, gate, keys, values, table, bias, plan]


def golden(args, histories):
    q, k, v, gate, keys, values, table, *_ = args
    out = []
    for seq, past in enumerate(histories):
        start = seq * COMPUTE
        prompt_pages = table[seq].long()
        history_k = keys[0].index_select(1, prompt_pages).reshape(2, CONTEXT, DIM)[:, :past]
        history_v = values[0].index_select(1, prompt_pages).reshape(2, CONTEXT, DIM)[:, :past]
        local_k = k[start:start + BLOCK].reshape(BLOCK, 2, DIM).transpose(0, 1)
        local_v = v[start:start + BLOCK].reshape(BLOCK, 2, DIM).transpose(0, 1)
        all_k = torch.cat((history_k, local_k), 1).repeat_interleave(6, 0).float()
        all_v = torch.cat((history_v, local_v), 1).repeat_interleave(6, 0).float()
        query = q[start:start + BLOCK].reshape(BLOCK, HEADS, DIM).transpose(0, 1).float()
        raw = (query @ all_k.transpose(1, 2)).bfloat16()
        scores = (raw.float() / DIM ** .5).bfloat16().float()
        probabilities = scores.softmax(-1).bfloat16().float()
        values_at_rows = (probabilities @ all_v).bfloat16().transpose(0, 1).reshape(BLOCK, -1)
        weight = gate[start:start + BLOCK].float().sigmoid().bfloat16()
        out.append((values_at_rows.float() * weight.float()).bfloat16())
    return torch.cat(out).float()


def main():
    import sys
    torch.set_num_threads(2)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0], num_sub_workers=0))
    cases = [(17, 127, 255, 503), (511, 639, 767, 896),
             (0, 126, 127, 255, 503, 511, 639, 769), (511, 527, 583, 639, 711, 767, 832, 896)]
    arms, args, programs = ("per_request", "batched"), {}, {}
    rng = torch.Generator().manual_seed(613)
    for histories in cases:
        batch = len(histories)
        args[histories] = input_tensors(histories, rng)
        out = torch.empty((batch * BLOCK, HEADS * DIM), dtype=torch.bfloat16)
        for arm in arms:
            if (arm, batch) not in programs:
                programs[arm, batch] = entry(batch, arm == "batched").compile(*args[histories], out, config=config)
    if "--compile-only" in sys.argv:
        from pypto.runtime.distributed_runner import _assemble_chip_callables
        for program in programs.values():
            _assemble_chip_callables(program)
        print("Standalone variants compiled", len(programs))
        return
    results = []
    with DistributedWorker(list(programs.values()), config=config) as worker:
        for histories, inputs in args.items():
            batch = len(histories)
            for_input = [worker.alloc_tensor(value.shape, value.dtype, init=value) for value in inputs]
            host = torch.empty((batch * BLOCK, HEADS * DIM), dtype=torch.bfloat16)
            device_out = worker.alloc_tensor(host.shape, host.dtype)
            times, actual, profiles = {arm: [] for arm in arms}, {}, {}

            def run(arm, run_config=config):
                mark = perf_counter_ns()
                worker.run(programs[arm, batch], *for_input, device_out, config=run_config)
                return (perf_counter_ns() - mark) / 1000

            for arm in arms:
                for _ in range(8):
                    run(arm)
            for repeat in range(30):
                for arm in arms if repeat % 2 == 0 else tuple(reversed(arms)):
                    times[arm].append(run(arm))
            expected = golden(inputs, histories)
            for arm in arms:
                run(arm, replace(config, enable_chip_swimlane=1))
                worker.copy_from(host.data_ptr(), device_out.data_ptr, host.nbytes)
                actual[arm] = host.float()
                torch.testing.assert_close(actual[arm], expected, rtol=.025, atol=.002)
                traces = Path(programs[arm, batch].output_dir).rglob("merged_swimlane*.json")
                trace = max(traces, key=lambda path: path.stat().st_mtime_ns, default=None)
                if trace is not None:
                    destination = Path(f"trace-{len(results)}-{arm}.json")
                    destination.write_bytes(trace.read_bytes())
                    profiles[arm] = str(destination)
            size = len(results)
            difference = (actual[arms[0]] - actual[arms[1]]).abs()
            results.append(dict(batch=batch, histories=histories, context=CONTEXT, block_rows=BLOCK,
                                head_size=DIM, heads=HEADS, kv_heads=2, dtype="bfloat16",
                                wall_us={name: median(t) for name, t in times.items()}, raw_us=times,
                                max_abs_between_kernels=float(difference.max()), equal=bool(difference.max() == 0),
                                torch_max_abs={name: float((value - expected).abs().max())
                                               for name, value in actual.items()}, profiles=profiles))
            for handle in [*for_input, device_out]:
                worker.free_tensor(handle)
            Path("attention.json").write_text(json.dumps(results, indent=2) + "\n")
            print("Measured shape", size, histories, results[-1]["wall_us"], flush=True)


if __name__ == "__main__":
    main()
