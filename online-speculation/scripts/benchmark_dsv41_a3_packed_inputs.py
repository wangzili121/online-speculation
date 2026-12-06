#!/usr/bin/env python3
"""Pair the packed Verify and Prefill metadata assembly on identical request groups."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import torch
from models.deepseek_v4_1_flash_a3 import config as C
from models.deepseek_v4_1_flash_a3.host import prepare_prefill_inputs
from models.deepseek_v4_1_flash_a3.packed import PackedSession


def load_baseline(name, path):
    spec = spec_from_file_location("models.deepseek_v4_1_flash_a3." + name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_engram(width):
    def lookup(ids, n, offset, **kwargs):
        return torch.tensor(ids, dtype=torch.bfloat16)[None, :, None].expand(2, n, width)

    def lookup_packed(requests, capacity):
        ids = [token for tokens, _, _ in requests for token in tokens]
        result = torch.zeros((2, capacity, width), dtype=torch.bfloat16)
        result[:, :len(ids)] = lookup(ids, len(ids), 0)
        return result

    return SimpleNamespace(lookup=lookup, lookup_packed=lookup_packed)


def measure(args):
    prior = load_baseline("_packed_prior", args.baseline)
    factories = {"baseline": prior.PackedSession, "candidate": PackedSession}
    hidden = C.FLASH.hidden_size
    if args.model:
        from models.deepseek_v4_1_flash_a3.engram import HostEngram
        from models.deepseek_v4_1_flash_a3.weights import Checkpoint
        from tokenizers import Tokenizer

        checkpoint = Checkpoint(args.model)
        tokenizer = Tokenizer.from_file(str(checkpoint.root / "tokenizer.json"))
        engrams = {"candidate": HostEngram(checkpoint, tokenizer)}
        engrams["baseline"] = (load_baseline("_engram_prior", args.baseline_engram).HostEngram(checkpoint, tokenizer)
                               if args.baseline_engram else engrams["candidate"])

    inputs = []
    for context in (512, 8192, 16384):
        template = prepare_prefill_inputs(torch.empty(0, hidden, dtype=torch.bfloat16), 16,
                                          max_seq_len=context, request_slots=2)
        table = torch.zeros(4, 32)
        graphs = SimpleNamespace(
            host_io=dict(idle_inputs=(template, template)), rope_tables=(table, table),
            weights=SimpleNamespace(lookup_rows=lambda ids: ids[:, None].expand(-1, hidden).to(torch.bfloat16)),
            engram=synthetic_engram(template["engram_lookup"].shape[-1]),
        )
        for phase, owners, rows in (
            ("prefill", 1, (7, 1)), ("verify", 1, (4,)), ("verify", 1, (8,)),
            ("verify", 1, (1, 1)), ("verify", 1, (4, 4)), ("verify", 2, (8, 1)),
            ("verify", 4, (8, 8)), ("verify", 4, (16,)),
        ):
            sessions = {}
            if args.model:
                for engram in engrams.values():
                    engram.history.clear()
            for name, factory in factories.items():
                inputs_graphs = graphs
                if args.model:
                    inputs_graphs = SimpleNamespace(
                        host_io=graphs.host_io, rope_tables=graphs.rope_tables, engram=engrams[name],
                        weights=SimpleNamespace(
                            lookup_rows=lambda ids: checkpoint.tensor_rows("embed.weight", ids).bfloat16(),
                        ),
                    )
                sessions[name] = factory(inputs_graphs, 2, context, (16, 16))
            index = int(phase == "verify")
            if not index:
                # Stage the short final chunk of a larger prompt for one request and
                # the first chunk of a longer prompt for the other.
                committed = (C.BLOCK_SIZE - 2, 0)
            else:
                committed = (min(C.BLOCK_SIZE - 2, context - 32), context - 32)
            groups = {}
            for name, session in sessions.items():
                requests = []
                for owner in range(owners):
                    for slot, width in enumerate(rows):
                        start = committed[slot] if owners == 1 else context - 18 - owner
                        end = start + width
                        handle = session.admit(f"{owner}/{slot}", owner,
                                               start if index else end + (3 if slot else 0))
                        record = session._lookup(handle)
                        record.committed = start
                        base = slot * session._pages_per_slot
                        record.pages = list(range(base, base + (start + C.BLOCK_SIZE - 1) // C.BLOCK_SIZE))
                        if args.model:
                            session.graphs.engram.hash_ids(torch.arange(start) % 251, request_id=handle)
                        requests.append((handle, tuple(range(1 + owner, width + 1 + owner))))
                groups[name] = session._group_queries(index, requests, verify=bool(index))[1][:owners]
            timings = {name: [] for name in sessions}
            order = tuple(sessions)
            for step in range(args.warmup + args.rounds):
                output = {}
                for name in order if step % 2 == 0 else order[::-1]:
                    session = sessions[name]
                    start = perf_counter_ns()
                    output[name] = [session._inputs(group, index, 16, sample_all=bool(index)) for group in groups[name]]
                    elapsed = (perf_counter_ns() - start) / 1000
                    if step >= args.warmup:
                        timings[name].append(elapsed)
                for a, b in zip(output["baseline"], output["candidate"], strict=True):
                    values_a, sampled_a, count_a = a
                    values_b, sampled_b, count_b = b
                    assert count_a == count_b and values_a.keys() == values_b.keys()
                    assert [(h.request_id, row) for h, row in sampled_a] == [(h.request_id, row) for h, row in sampled_b]
                    for key, value in values_a.items():
                        if isinstance(value, torch.Tensor):
                            other = values_b[key]
                            assert value.shape == other.shape and value.dtype == other.dtype
                            assert torch.equal(value.contiguous().view(torch.uint8),
                                               other.contiguous().view(torch.uint8)), key
            history_checked = bool(args.model)
            if history_checked:
                for a_group, b_group in zip(groups["baseline"], groups["candidate"], strict=True):
                    for (a, _), (b, _) in zip(a_group, b_group, strict=True):
                        corrected = []
                        assert torch.equal(engrams["baseline"].history[a.handle], engrams["candidate"].history[b.handle])
                        for name, record in (("baseline", a), ("candidate", b)):
                            engram = engrams[name]
                            position = record.committed + 1
                            engram.history[record.handle] = engram.history[record.handle][:position]
                            corrected.append(engram.lookup([2307], 1, position, request_id=record.handle))
                        assert torch.equal(*corrected)
            inputs.append(dict(context_capacity=context, phase=phase, owners=owners, rows_per_owner=rows,
                               history_checked=history_checked,
                               byte_exact=True, median_us={name: median(v) for name, v in timings.items()},
                               samples_us=timings))
    source = "checkpoint" if args.model else "deterministic synthetic tensors"
    return dict(passed=True, scope="packed host input assembly without device upload", weights=source,
                torch=torch.__version__, threads=1, warmup=args.warmup, rounds=args.rounds, cases=inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--model", type=Path, help="Use real checkpoint embeddings and Engram rows")
    parser.add_argument("--baseline-engram", type=Path, help="Also compare against this prior engram.py")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", default=90, type=int)
    parser.add_argument("--warmup", default=10, type=int)
    args = parser.parse_args()
    if min(args.rounds, args.warmup) < 1:
        parser.error("Use positive sample counts")
    if args.baseline_engram and not args.model:
        parser.error("--baseline-engram requires --model")
    torch.set_num_threads(1)
    report = measure(args)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(passed=True, cases=len(report["cases"]))))


if __name__ == "__main__":
    main()
