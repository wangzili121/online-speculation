#!/usr/bin/env python3
"""Compare complete host Draft staging images with a pinned ResidentDraft."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from types import SimpleNamespace

import torch
from models.deepseek_v4_1_flash_a3.config import FLASH, MAX_LOGIT_ROWS
from models.deepseek_v4_1_flash_a3.orthrus_draft.resident import DraftGeometry, ResidentDraft, make_draft_input_images


def measure(baseline, rounds, warmup):
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(78124)
    embeddings = torch.randn((2, FLASH.hidden_size), generator=generator).bfloat16()
    cases = []
    for block in (4, 8, 16, 32):
        for context in (512, 16384):
            shape = DraftGeometry(block, context, 1)
            units = FLASH.qk_rope_head_dim // 2
            cosine = torch.randn(2, context, units, generator=generator)
            staging = {}
            for tag, cls in (("baseline", baseline), ("current", ResidentDraft)):
                draft = cls.__new__(cls)
                draft.geometry = shape
                draft.mask_token_id = 128803
                draft.inputs = make_draft_input_images(block, shape.buckets[0])
                engram = torch.randn(draft.inputs.fields[0]["engram_rows"].shape, generator=generator).bfloat16()
                if tag == "baseline":
                    recorded = engram
                draft.graphs = SimpleNamespace(
                    weights=SimpleNamespace(lookup_rows=lambda ignored: embeddings),
                    engram=SimpleNamespace(lookup=lambda *a, matrix=recorded, **kw: matrix),
                    rope_tables=(cosine, -cosine),
                )
                staging[tag] = draft
            positions = (0, 127, 128, 129, (context - block) // 2, context - block)
            pages = list(reversed(range(shape.pages)))
            durations = {tag: [] for tag in staging}
            for step in range(rounds + warmup):
                tags = tuple(staging)
                position = positions[step % len(positions)]
                candidates = (step % min(block - 1, MAX_LOGIT_ROWS)) + 1
                for tag in tags if step % 2 == 0 else tags[::-1]:
                    start = perf_counter_ns()
                    staging[tag]._stage("request", position, pages, 455, candidates)
                    if step >= warmup:
                        durations[tag].append((perf_counter_ns() - start) / 1000)
                assert torch.equal(staging["baseline"].inputs.images, staging["current"].inputs.images)
            cases.append(dict(block=block, context=context, mixed_positions=list(positions), byte_exact=True,
                              samples_us=durations, median_us={name: median(t) for name, t in durations.items()}))
    return dict(passed=True, scope="host Draft preparation, pre-materialized real-shape lookup outputs",
                rounds=rounds, warmup=warmup, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=600)
    parser.add_argument("--warmup", type=int, default=24)
    args = parser.parse_args()
    name = "models.deepseek_v4_1_flash_a3.orthrus_draft._resident_baseline"
    spec = spec_from_file_location(name, args.baseline)
    previous = module_from_spec(spec)
    sys.modules[name] = previous
    spec.loader.exec_module(previous)
    result = measure(previous.ResidentDraft, args.rounds, args.warmup)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps([dict(k=c["block"], context=c["context"], medians=c["median_us"]) for c in result["cases"]]))


if __name__ == "__main__":
    main()
