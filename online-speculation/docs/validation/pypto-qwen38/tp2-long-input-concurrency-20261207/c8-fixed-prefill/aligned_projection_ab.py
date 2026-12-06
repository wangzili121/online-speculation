"""Compare aligned paired projections during real C8 rolling prefill."""

from collections import Counter, defaultdict
from time import monotonic_ns

from compare_inputs import PATTERNS, OUTPUT, VOCAB, first_difference, run
from serving.orthrus.runner import OrthrusRunner


def compare(engine, prompts, references, report, save):
    runner = engine.runner
    scheduler = engine.scheduler
    assert isinstance(runner, OrthrusRunner) and scheduler._preserve_prefill_chunks
    propose, execute = runner._propose, runner._execute
    canonical = references[1, True]["outputs"]
    prompts = prompts[1:]
    oracle = {tuple(prompt): (i, ids) for i, (prompt, ids) in enumerate(zip(prompts, canonical, strict=True))}
    cap = scheduler.long_prefill_token_threshold
    prefill, seen = {}, Counter()
    pattern = ()
    route_times = defaultdict(lambda: [0, 0])
    phase = None
    worker = runner._worker_call

    def observe(kind, slots, ids, positions, previous=None, snapshot_mode=0, fused=False):
        nonlocal phase
        if kind == "target":
            prefill_count = sum(slot.phase == "prefill" for slot in slots)
            phase = ("mixed" if prefill_count < len(slots) else "prefill") if prefill_count else (
                "verify" if snapshot_mode else "decode")
            for slot, rows, start in zip(slots, ids, positions, strict=True):
                if slot.phase == "prefill":
                    index, _ = oracle[tuple(slot.request.prompt_ids)]
                    prefill.setdefault(index, []).append((start, len(rows)))
        try:
            return execute(kind, slots, ids, positions, previous, snapshot_mode, fused)
        finally:
            phase = None

    def trace(method, *args, **kwargs):
        if method != "run" or phase is None or args[0] is not runner.programs["target"]:
            return worker(method, *args, **kwargs)
        rows, projection = args[1].shape[-1], int(args[-2])
        record = route_times[phase, rows, projection]
        start = monotonic_ns()
        result = worker(method, *args, **kwargs)
        record[0] += 1
        record[1] += monotonic_ns() - start
        return result

    def replay(requests, **kwargs):
        result = []
        for (slot, count), (candidates, law) in zip(requests, propose(requests, **kwargs), strict=True):
            assert law is None
            index, tokens = oracle[tuple(slot.request.prompt_ids)]
            offset = slot.generated_count
            keep = min(pattern[(seen[index] + index) % len(pattern)], count)
            seen[index] += 1
            candidates = list(candidates)
            candidates[:keep] = tokens[offset:offset + keep]
            if keep < count:
                candidates[keep] = (tokens[offset + keep] + 1) % VOCAB
            result.append((candidates, law))
        return result

    runner._execute = observe
    runner._worker_call = trace
    try:
        cases = (("near", False), ("near", True), ("real", True), ("real", False),
                 ("all_candidates", False), ("all_candidates", True))
        for mode, paired in cases:
            runner._orthrus_pair_aligned_prefill = paired
            pattern = (7,) if mode == "all_candidates" else PATTERNS.get(mode, ())
            runner._propose = replay if pattern else propose
            prefill.clear()
            seen.clear()
            route_times.clear()
            row = run(engine, prompts, 8, OUTPUT, rolling=True)
            assert sorted(prefill) == list(range(len(prompts)))
            for i, chunks in prefill.items():
                expected = [(start, min(cap, len(prompts[i]) - start))
                            for start in range(0, len(prompts[i]), cap)]
                assert chunks == expected, (i, chunks, expected)
            changed = first_difference(canonical, row["outputs"])
            stats = row["stats"]
            accepted = stats["accepted"]/stats["rounds"] if stats["rounds"] else None
            routes = [dict(phase=key[0], rows=key[1], projection=key[2], calls=value[0], worker_ns=value[1])
                      for key, value in sorted(route_times.items())]
            row.update(mode=mode, first_difference=changed, accepted_per_round=accepted,
                       paired_projections=paired, phases=routes, prefill_chunks=dict(prefill))
            report["samples"].append(row)
            save()
            print("Aligned prefill A/B", mode, paired, row["tok_s"], accepted, changed, flush=True)
            assert changed is None, (mode, paired, changed)
            assert any(route["phase"] in ("prefill", "mixed") and route["rows"] % 256 == 0
                       and route["projection"] == (13 if paired else 9) for route in routes), routes
    finally:
        runner._execute, runner._propose = execute, propose
        runner._worker_call = worker
