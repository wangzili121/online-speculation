"""Verify canonical prefill through the default Orthrus serving entry point."""

from collections import Counter

from compare_inputs import PATTERNS, OUTPUT, VOCAB, first_difference, run
from serving.orthrus.runner import OrthrusRunner


def compare(engine, prompts, references, report, save):
    runner = engine.runner
    scheduler = engine.scheduler
    assert isinstance(runner, OrthrusRunner) and scheduler._preserve_prefill_chunks
    base = super(OrthrusRunner, runner)._run_batch
    speculative = runner._run_batch
    propose, execute = runner._propose, runner._execute
    canonical = references[1, True]["outputs"]
    prompts = prompts[1:]
    oracle = {tuple(prompt): (i, ids) for i, (prompt, ids) in enumerate(zip(prompts, canonical, strict=True))}
    cap = scheduler.long_prefill_token_threshold
    prefill, seen = {}, Counter()
    pattern = ()

    def observe(kind, slots, ids, positions, previous=None, snapshot_mode=0, fused=False):
        if kind == "target":
            for slot, rows, start in zip(slots, ids, positions, strict=True):
                if slot.phase == "prefill":
                    index, _ = oracle[tuple(slot.request.prompt_ids)]
                    prefill.setdefault(index, []).append((start, len(rows)))
        return execute(kind, slots, ids, positions, previous, snapshot_mode, fused)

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
    try:
        cases = [(8, "ordinary"), (8, "real"), (8, "near"), (8, "high")]
        cases.extend((batch, mode) for batch in (1, 2, 3, 4) for mode in ("real", "near"))
        for batch, mode in cases:
            runner._run_batch = base if mode == "ordinary" else speculative
            pattern = PATTERNS.get(mode, ())
            runner._propose = replay if pattern else propose
            prefill.clear()
            seen.clear()
            row = run(engine, prompts, batch, OUTPUT, rolling=True)
            assert sorted(prefill) == list(range(len(prompts)))
            for i, chunks in prefill.items():
                expected = [(start, min(cap, len(prompts[i]) - start))
                            for start in range(0, len(prompts[i]), cap)]
                assert chunks == expected, (i, chunks, expected)
            changed = first_difference(canonical, row["outputs"])
            stats = row["stats"]
            accepted = stats["accepted"]/stats["rounds"] if stats["rounds"] else None
            row.update(mode=mode, first_difference=changed, accepted_per_round=accepted,
                       prefill_chunks=dict(prefill))
            report["samples"].append(row)
            save()
            print("Release stable prefill", batch, mode, row["tok_s"], accepted, changed, flush=True)
            assert changed is None, (batch, mode, changed)
    finally:
        runner._execute, runner._run_batch, runner._propose = execute, speculative, propose
