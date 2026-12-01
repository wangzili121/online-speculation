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


def make_engram_fixture(generator):
    from models.deepseek_v4_1_flash_a3.engram import HostEngram

    layers = len(FLASH.engram_layer_ids)
    width = FLASH.engram_head_dim
    ngram = FLASH.engram_max_ngram_size
    columns = (ngram - 1) * FLASH.engram_n_heads
    codes = torch.randint(-127, 128, (4096, width), dtype=torch.int8, generator=generator)
    scales = torch.rand((4096, width // 32), generator=generator).div_(128)

    def tensor_rows(name, ids):
        source = scales if name.endswith(".scale") else codes
        return source[ids.remainder(len(source))]

    lookup = HostEngram.__new__(HostEngram)
    lookup.checkpoint = SimpleNamespace(tensor_rows=tensor_rows)
    lookup.token_map = torch.arange(FLASH.vocab_size)
    lookup.pad_id, lookup.history = 0, {}
    lookup.primes = torch.full((layers, columns), 65537, dtype=torch.int64)
    lookup.offsets = lookup.primes.cumsum(-1) - lookup.primes
    lookup.multipliers = torch.randint(1, 1 << 40, (layers, ngram), dtype=torch.int64, generator=generator) * 2 + 1
    return lookup


def measure(baseline, rounds, warmup, checkpoint=None, *, engram_fixture=False):
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(78124)
    embeddings = torch.randn((2, FLASH.hidden_size), generator=generator).bfloat16()
    cases = []
    weights = engram_lookup = None
    if checkpoint is not None:
        from tokenizers import Tokenizer
        from models.deepseek_v4_1_flash_a3.engram import HostEngram
        from models.deepseek_v4_1_flash_a3.weights import Checkpoint, ResidentWeights

        source = Checkpoint(checkpoint)
        weights = ResidentWeights(source)
        engram_lookup = HostEngram(source, Tokenizer.from_file(str(checkpoint / "tokenizer.json")))
    elif engram_fixture:
        engram_lookup = make_engram_fixture(generator)
    request_ids = ("request", "second-request") if engram_lookup is not None else ("request",)
    if engram_lookup is not None:
        for request_id in request_ids:
            history = torch.randint(0, FLASH.vocab_size, (16384,), generator=generator)
            engram_lookup.hash_ids(history, request_id=request_id)
        originals = dict(engram_lookup.history)
    for block in (4, 8, 16, 32):
        for context in (512, 16384):
            shape = DraftGeometry(block, context, 1)
            units = FLASH.qk_rope_head_dim // 2
            cosine = torch.randn(2, context, units, generator=generator)
            staging = {}
            mask_token_id = 128803
            size = make_draft_input_images(block, shape.buckets[0]).fields[0]["engram_rows"].shape
            recorded = torch.randn(size, generator=generator).bfloat16()

            def lookup_mock(ids, capacity, *args, **kwargs):
                if "request_id" not in kwargs:
                    return recorded[:, -capacity:]
                return recorded[:, :capacity]

            for tag, cls in (("baseline", baseline), ("current", ResidentDraft)):
                draft = cls.__new__(cls)
                draft.geometry = shape
                draft.mask_token_id = mask_token_id
                draft.inputs = make_draft_input_images(block, shape.buckets[0])
                draft.graphs = SimpleNamespace(
                    weights=weights or SimpleNamespace(lookup_rows=lambda ids: embeddings[(ids == mask_token_id).long()]),
                    engram=engram_lookup or SimpleNamespace(lookup=lookup_mock),
                    rope_tables=(cosine, -cosine),
                )
                if hasattr(draft, "_prepare_staging_constants"):
                    draft._prepare_staging_constants()
                staging[tag] = draft
            positions = (0, 1, 3, 127, 128, 129, 255, 256, 257, (context - block) // 2, context - block)
            pages = list(reversed(range(shape.pages)))
            anchors = torch.randint(0, FLASH.vocab_size, (len(positions),), generator=generator).tolist()
            anchors[2] = mask_token_id
            durations = {tag: [] for tag in staging}
            for step in range(rounds + warmup):
                tags = tuple(staging)
                position = positions[step % len(positions)]
                anchor = anchors[step % len(anchors)]
                candidates = (step % min(block - 1, MAX_LOGIT_ROWS)) + 1
                for tag in tags if step % 2 == 0 else tags[::-1]:
                    start = perf_counter_ns()
                    staging[tag]._stage(request_ids[step % len(request_ids)], position, pages, anchor, candidates)
                    if step >= warmup:
                        durations[tag].append((perf_counter_ns() - start) / 1000)
                assert torch.equal(staging["baseline"].inputs.images, staging["current"].inputs.images)
            cases.append(dict(block=block, context=context, mixed_positions=list(positions), byte_exact=True,
                              samples_us=durations, median_us={name: median(t) for name, t in durations.items()}))
    if engram_lookup is not None:
        assert all(engram_lookup.history[handle] is previous for handle, previous in originals.items())
    scope = "host Draft preparation, pre-materialized real-shape lookup outputs"
    if checkpoint:
        scope = "host Draft preparation with W8A8 checkpoint embedding and Engram reads"
    if engram_fixture:
        scope = "host Draft preparation with the production Engram hash and decode over synthetic table rows"
    return dict(passed=True, scope=scope, checkpoint=str(checkpoint) if checkpoint else None,
                rounds=rounds, warmup=warmup, request_count=len(request_ids), cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--engram-fixture", action="store_true")
    parser.add_argument("--rounds", type=int, default=600)
    parser.add_argument("--warmup", type=int, default=24)
    args = parser.parse_args()
    name = "models.deepseek_v4_1_flash_a3.orthrus_draft._resident_baseline"
    spec = spec_from_file_location(name, args.baseline)
    previous = module_from_spec(spec)
    sys.modules[name] = previous
    spec.loader.exec_module(previous)
    result = measure(previous.ResidentDraft, args.rounds, args.warmup, args.checkpoint,
                     engram_fixture=args.engram_fixture)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps([dict(k=c["block"], context=c["context"], medians=c["median_us"]) for c in result["cases"]]))


if __name__ == "__main__":
    main()
