"""Compare eager writeback and deferred GDN commit for wide verification."""

from hashlib import sha256
from itertools import accumulate
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import pypto.language as pl
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from pypto.runtime.distributed_runner import _assemble_chip_callables
import torch

from factor_kernel import DIM, FACTOR_STRIDE, HEADS, LAYERS, ROWS, SLOTS, record_prefix, restore

WIDTH = HEADS * DIM
LAYER_ROWS = ROWS * LAYERS


def graph(deferred, restore_only):
    @pl.jit(auto_scope=False)
    def chip(conv: pl.Tensor, queries: pl.Tensor, keys: pl.Tensor, decay: pl.Tensor, beta: pl.Tensor,
             counts: pl.Tensor, offsets: pl.Tensor, slots: pl.Tensor, accepted: pl.Tensor, resume: pl.Tensor,
             states: pl.InOut[pl.Tensor], full: pl.InOut[pl.Tensor], checkpoint: pl.InOut[pl.Tensor],
             factors: pl.InOut[pl.Tensor], out: pl.InOut[pl.Tensor]):
        if restore_only:
            restore(states, full, checkpoint, factors, counts, slots, accepted, deferred)
        else:
            for layer in pl.range(LAYERS):
                row = layer * ROWS
                conv_layer = pl.slice(conv, [ROWS, 5120], [row, 0])
                q_layer = pl.slice(queries, [ROWS, 1024], [row, 0])
                k_layer = pl.slice(keys, [ROWS, 1024], [row, 0])
                d_layer = pl.slice(decay, [ROWS, 32], [row, 0])
                b_layer = pl.slice(beta, [ROWS, 32], [row, 0])
                result = pl.slice(out, [ROWS, WIDTH], [row, 0])
                record_prefix(conv_layer, q_layer, k_layer, d_layer, b_layer, counts, offsets,
                              slots, states, full, result, layer, 2, resume, checkpoint, factors, deferred)
        return states, out

    @pl.jit.host
    def entry(conv: pl.Tensor, queries: pl.Tensor, keys: pl.Tensor, decay: pl.Tensor, beta: pl.Tensor,
              counts: pl.Tensor, offsets: pl.Tensor, slots: pl.Tensor, accepted: pl.Tensor, resume: pl.Tensor,
              states: pl.InOut[pl.Tensor], full: pl.InOut[pl.Tensor], checkpoint: pl.InOut[pl.Tensor],
              factors: pl.InOut[pl.Tensor], out: pl.InOut[pl.Tensor]):
        return chip(conv, queries, keys, decay, beta, counts, offsets, slots, accepted, resume,
                    states, full, checkpoint, factors, out, device=0)

    return entry


def digest(tensor):
    return sha256(memoryview(tensor.view(torch.uint8).numpy()).cast("B")).hexdigest()


def main():
    torch.manual_seed(142)
    torch.set_num_threads(4)
    cfg = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    bf, fp, it = torch.bfloat16, torch.float32, torch.int32
    inputs = (((LAYER_ROWS, 5120), bf), ((LAYER_ROWS, 1024), fp), ((LAYER_ROWS, 1024), fp),
              ((LAYER_ROWS, 32), fp), ((LAYER_ROWS, 32), fp))
    state_shape = (SLOTS, LAYERS, HEADS, DIM, DIM)
    full_shape = (4, SLOTS * 2, LAYERS, WIDTH, DIM)
    checkpoint_shape = (SLOTS * LAYERS * WIDTH, DIM)
    factor_shape = (8 * FACTOR_STRIDE, DIM)
    out_shape = (LAYER_ROWS, WIDTH)
    outputs = ((state_shape, fp), (full_shape, fp), (checkpoint_shape, fp), (factor_shape, fp), (out_shape, bf))
    shapes = (*inputs, *(((SLOTS,), it),) * 5, *outputs)
    spec = [torch.empty(s, dtype=t, device="meta") for s, t in shapes]
    programs = [graph(deferred, restoring).compile(*spec, config=cfg)
                for deferred in (False, True) for restoring in (False, True)]
    for program in programs:
        _assemble_chip_callables(program)
    if "--compile-only" in sys.argv:
        return
    projections = [
        torch.randn(inputs[0][0]).mul_(0.1).bfloat16(),
        *(torch.nn.functional.normalize(torch.randn(LAYER_ROWS, 8, DIM), dim=-1).flatten(1) for _ in range(2)),
        torch.rand(inputs[3][0]).mul_(-0.5),
        torch.rand(inputs[4][0]).bfloat16().float(),
    ]
    initial = torch.randn(state_shape, dtype=fp).mul_(0.025).share_memory_()
    state_cpu = torch.empty(state_shape, dtype=fp).share_memory_()
    output_cpu = torch.empty(out_shape, dtype=bf).share_memory_()
    with DistributedWorker(programs, config=cfg, persistent=True,
                           inherited_host_tensors=[initial, state_cpu, output_cpu]) as worker:
        resident = [
            *(worker.alloc_tensor(t.shape, t.dtype, init=t) for t in projections),
            *(worker.alloc_tensor((SLOTS,), it) for _ in range(5)),
            *(worker.alloc_tensor(s, d) for s, d in outputs),
        ]
        states, _, _, _, result = resident[10:]
        records = []
        for live, profile in ((8, "near"), (16, "near"), (32, "first_reject"),
                              (32, "near"), (32, "all_accepted")):
            widths = [8] * live + [0] * (SLOTS - live)
            pattern = {"near": (4,5,5,6,5,5,5,5), "first_reject": (1,), "all_accepted": (8,)}[profile]
            accepted = [pattern[slot % len(pattern)] for slot in range(live)] + [0] * (SLOTS - live)
            mapping = (widths, [0, *accumulate(widths[:-1])], list(range(SLOTS - 1, -1, -1)), accepted,
                       [0] * SLOTS)
            for device, values in zip(resident[5:10], mapping, strict=True):
                cpu = torch.tensor(values, dtype=it)
                worker.copy_to(device.data_ptr, cpu.data_ptr(), cpu.nbytes)
            timing = [[], []]
            invariants = []
            for trial in range(9):
                for arm in ((0, 1) if trial % 2 == 0 else (1, 0)):
                    worker.copy_to(states.data_ptr, initial.data_ptr(), initial.nbytes)
                    start = perf_counter_ns()
                    worker.run(programs[arm * 2], *resident, config=cfg)
                    forwarded = perf_counter_ns()
                    if trial == 0 and arm == 1:
                        worker.copy_from(state_cpu.data_ptr(), states.data_ptr, state_cpu.nbytes)
                        assert torch.equal(state_cpu, initial), "Deferred draft modified the committed GDN state"
                    worker.run(programs[arm * 2 + 1], *resident, config=cfg)
                    restored = perf_counter_ns()
                    if trial >= 2:
                        timing[arm].append([(forwarded - start) / 1e6, (restored - forwarded) / 1e6])
                    if trial == 0:
                        worker.copy_from(output_cpu.data_ptr(), result.data_ptr, output_cpu.nbytes)
                        worker.copy_from(state_cpu.data_ptr(), states.data_ptr, state_cpu.nbytes)
                        states_digest = digest(state_cpu)
                        verified = output_cpu.view(LAYERS, ROWS, WIDTH)[:, :sum(widths)].contiguous()
                        assert torch.isfinite(verified).all() and torch.count_nonzero(verified)
                        invariants.append((digest(verified), states_digest))
            assert invariants[0] == invariants[1], (live, invariants)
            record = dict(live=live, profile=profile, accepted=accepted[:live], exact=True, hashes=invariants[0],
                          medians_ms=[list(map(median, zip(*arm))) for arm in timing],
                          timing_ms=timing)
            records.append(record)
            print("factor", live, record["medians_ms"], invariants[0], flush=True)
    factors_per_step = SLOTS * 48 * HEADS * 6 * DIM * 4
    bytes_per_rank = {
        "packed_checkpoint_gdn_48_layers": SLOTS * 48 * WIDTH * DIM * 4 + 6 * factors_per_step,
        "deferred_factors_gdn_48_layers": 8 * factors_per_step,
    }
    report = dict(complete=True, card=os.environ["ASCEND_RT_VISIBLE_DEVICES"], timed_layers=LAYERS,
                  budget_bytes_per_rank=bytes_per_rank, convolution_included=False,
                  variants=["packed_checkpoint", "deferred_commit"], samples=records)
    Path("target-deferred-gdn-commit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
