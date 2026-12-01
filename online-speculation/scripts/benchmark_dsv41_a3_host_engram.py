#!/usr/bin/env python3
"""Compare short HostEngram lookups with pinned baseline code."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from benchmark_dsv41_a3_draft_preparation import make_engram_fixture
from models.deepseek_v4_1_flash_a3.engram import HostEngram


def measure(previous, warmup, rounds, checkpoint=None):
    torch.set_num_threads(1)
    seed = torch.Generator().manual_seed(78328)
    if checkpoint is None:
        lookup = make_engram_fixture(seed)
        scope = "Engram CPU with production hashing and synthetic table rows"
    else:
        from models.deepseek_v4_1_flash_a3.weights import Checkpoint
        from tokenizers import Tokenizer

        lookup = HostEngram(Checkpoint(checkpoint), Tokenizer.from_file(str(checkpoint / "tokenizer.json")))
        scope = "Engram CPU with production hashing and W8A8 checkpoint tables"
    position = 4097
    lookup.hash_ids([140] * position, request_id="request")
    original = lookup.history["request"]
    functions = {"baseline": previous.lookup, "current": HostEngram.lookup}
    rows = []
    for count in (0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 128):
        capacities = (count, 16) if 0 < count < 16 else (max(count, 16),)
        for capacity in capacities:
            for repeated in ((True, False) if count > 1 else (False,)):
                tokens = [140] * count if repeated else torch.randint(0, 100_000, (count,), generator=seed).tolist()
                samples = {key: [] for key in functions}
                order = tuple(functions)
                for iteration in range(rounds + warmup):
                    outputs = {}
                    for key in order if iteration % 2 == 0 else order[::-1]:
                        mark = perf_counter_ns()
                        outputs[key] = functions[key](lookup, tokens, capacity, position,
                                                      request_id="request", commit=False)
                        elapsed = (perf_counter_ns() - mark) / 1000
                        if iteration >= warmup:
                            samples[key].append(elapsed)
                    assert torch.equal(*outputs.values())
                    assert not torch.count_nonzero(outputs["current"][:, count:])
                rows.append(dict(rows=count, capacity=capacity, duplicates=repeated, byte_exact=True,
                                 median_us={key: median(values) for key, values in samples.items()}, samples_us=samples))
    assert lookup.history["request"] is original
    return dict(passed=True, warmup=warmup, rounds=rounds, history=position, threads=1,
                scope=scope, checkpoint=str(checkpoint) if checkpoint else None, cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=250)
    args = parser.parse_args()
    if min(args.warmup, args.rounds) < 1:
        parser.error("Use positive warmup and sample counts")
    spec = spec_from_file_location("models.deepseek_v4_1_flash_a3._baseline_engram", args.baseline)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    result = measure(module.HostEngram, args.warmup, args.rounds, args.checkpoint)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(passed=True, cases=len(result["cases"]))))


if __name__ == "__main__":
    main()
