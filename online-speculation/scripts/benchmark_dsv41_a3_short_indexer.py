#!/usr/bin/env python3
"""Compare the short Draft Indexer on the same paged inputs."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from models.deepseek_v4_1_flash_a3.config import FLASH
from models.deepseek_v4_1_flash_a3.orthrus_draft.packed_indexer import TOPK, make_packed_draft_indexer, packed_index_controls
from pypto.backend import BackendType
from pypto.runtime import ChipWorker, ExecutionMode, RunConfig

from benchmark_dsv41_a3_compressed_history import trace_device


def measure(args, baseline):
    torch.set_num_threads(2)
    block, pages = args.block, 4
    cfg = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD,
                    device_id=args.device)
    capacity = max(16, block)
    heads, dim = FLASH.index_n_heads, FLASH.index_head_dim
    hidden, latent = FLASH.hidden_size, FLASH.q_lora_rank
    inactive = [torch.zeros(s, dtype=torch.bfloat16) for s in ((capacity, hidden), (capacity, latent),
                (latent, heads * dim), (hidden, heads))]
    inactive.extend(torch.zeros(capacity, 32) for _ in range(2))
    inactive.extend((torch.zeros(pages, 128, 1, dim // 2, dtype=torch.uint8),
                     torch.zeros(pages, 128, 1, dim // 32, dtype=torch.uint8)))
    page_table = [3, 0, 2, 1]
    cases = []
    outputs = (torch.empty(block, TOPK, dtype=torch.int32), torch.empty(block, dtype=torch.int32),
               torch.empty(block, TOPK, dtype=torch.float32))
    functions = {"baseline": baseline, "current": make_packed_draft_indexer}
    for ratio in (1, 2):
        controls = packed_index_controls(page_table, 0, ratio, block, bucket=512)[1:]
        programs = {name: entry(pages, 512, ratio, block).compile(*inactive, *controls, *outputs, config=cfg)
                    for name, entry in functions.items()}
        with ChipWorker(cfg) as worker:
            def upload(value):
                return worker.alloc_tensor(value.shape, value.dtype, init=value)

            inputs = [upload(value) for value in (*inactive, *controls)]
            dest = [upload(value) for value in outputs]
            for anchor in (0, 129, 397, 512, None):
                mixed = anchor is None
                if mixed:
                    table = torch.tensor([[3, -1, 2, 1]], dtype=torch.int32)
                    lengths = torch.tensor([0, 1, 127, 128, 129, 255, 397, 512], dtype=torch.int32)
                    lengths = lengths.repeat(capacity // 8)
                    controls = (table, torch.zeros_like(lengths), lengths)
                else:
                    controls = packed_index_controls(page_table, anchor, ratio, block, bucket=512)[1:]
                for x, handle in zip(controls, inputs[-3:], strict=True):
                    worker.copy_to(handle.data_ptr, x.data_ptr(), x.nbytes)
                table, _, lengths = controls
                positions = torch.arange(TOPK, dtype=torch.int32)
                selected_pages = table[0, positions // 128]
                physical = 128 * selected_pages + positions % 128
                valid = (positions < lengths[:block, None]) & (selected_pages >= 0)
                picked = torch.where(valid, physical, -1)
                expected = (picked, valid.sum(-1).int(), torch.where(valid, 0., -1e30))
                duration = {name: [] for name in programs}
                order = tuple(duration)
                for step in range(args.rounds + args.warmup):
                    for name in order if step % 2 == 0 else order[::-1]:
                        start = perf_counter_ns()
                        worker.run(programs[name], *inputs, *dest, config=cfg)
                        elapsed = (perf_counter_ns() - start) / 1000
                        if step >= args.warmup:
                            duration[name].append(elapsed)
                        for result, handle, reference in zip(outputs, dest, expected, strict=True):
                            worker.copy_from(result.data_ptr(), handle.data_ptr, result.nbytes)
                            assert torch.equal(result, reference), (ratio, anchor, name)
                cases.append(dict(ratio=ratio, anchor=anchor, visible=lengths[:block].tolist() if mixed else anchor // ratio,
                                  page_table=table.tolist(), byte_exact=True, samples_us=duration,
                                  median_us={name: median(values) for name, values in duration.items()}))
    if args.trace_log:
        trace_device(cases, args.trace_log, args.warmup, args.rounds)
    return dict(passed=True, block=block, bucket=512, rounds=args.rounds, warmup=args.warmup, cases=cases)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trace-log", type=Path)
    p.add_argument("--block", type=int, choices=(8, 16, 32), required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--warmup", type=int, default=5)
    args = p.parse_args()
    spec = spec_from_file_location(
        "models.deepseek_v4_1_flash_a3.orthrus_draft._index_baseline", args.baseline,
    )
    prior = module_from_spec(spec)
    spec.loader.exec_module(prior)
    result = measure(args, prior.make_packed_draft_indexer)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(passed=True, block=args.block, cases=len(result["cases"]))), flush=True)


if __name__ == "__main__":
    main()
