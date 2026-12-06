"""Compare fixed chunk boundaries with the current rolling scheduler."""

from collections import Counter

from chunk_replay import run_chunk_replay
from compare_inputs import PATTERNS, OUTPUT, VOCAB, first_difference, run
from serving.orthrus.runner import OrthrusRunner


def compare(engine, prompts, references, report, save):
    runner = engine.runner
    scheduler = engine.scheduler
    base = super(OrthrusRunner, runner)._run_batch
    speculative = runner._run_batch
    propose = runner._propose
    execute = runner._execute
    canonical = references[1, True]["outputs"]
    batch_ar = references[8, True]["outputs"]
    prompts = prompts[1:]
    oracle = {tuple(prompt): (i, ids) for i, (prompt, ids) in enumerate(zip(prompts, canonical, strict=True))}
    cap = scheduler.long_prefill_token_threshold
    assert cap == 256 and scheduler.token_budget == 1024
    assert scheduler.max_active == 8 and scheduler.speculative_tokens == 7
    prefill = {}
    seen = Counter()

    def observe(kind, slots, ids, positions, previous=None, snapshot_mode=0, fused=False):
        if kind == "target":
            for slot, rows, start in zip(slots, ids, positions, strict=True):
                if slot.phase == "prefill":
                    source = oracle.get(tuple(slot.request.prompt_ids))
                    if source is not None:
                        index, _ = source
                        prefill.setdefault(index, []).append((start, len(rows)))
        return execute(kind, slots, ids, positions, previous, snapshot_mode, fused)

    def replay(requests, **kwargs):
        drafted = propose(requests, **kwargs)
        result = []
        for (slot, count), (candidates, law) in zip(requests, drafted, strict=True):
            assert law is None
            source = oracle.get(tuple(slot.request.prompt_ids))
            if source is None:
                result.append((candidates, law))
                continue
            index, tokens = source
            offset = slot.generated_count
            lane = (seen[index] + index) % len(PATTERNS["near"])
            keep = min(PATTERNS["near"][lane], count)
            seen[index] += 1
            prefix = tokens[offset:offset+keep]
            if keep < count:
                candidates = [*prefix, (tokens[offset + keep] + 1) % VOCAB, *candidates[keep+1:]]
            else:
                candidates = prefix
            result.append((candidates, law))
        return result

    runner._execute = observe
    try:
        for keep_fixed, mode in ((False, "ordinary"), (True, "ordinary"),
                                 (False, "real"), (True, "real"), (True, "replay")):
            scheduler._preserve_prefill_chunks = keep_fixed
            runner._run_batch = base if mode == "ordinary" else speculative
            runner._propose = replay if mode == "replay" else propose
            prefill.clear()
            seen.clear()
            row = run(engine, prompts, 8, OUTPUT, rolling=True)
            assert sorted(prefill) == list(range(len(prompts)))
            broken = {i: chunks for i,chunks in prefill.items() if any(
                start % cap or width != min(cap, len(prompts[i]) - start) for start,width in chunks)}
            if keep_fixed:
                assert not broken, broken
            first = first_difference(canonical, row["outputs"])
            row.update(fixed_chunks=keep_fixed, mode=mode, first_difference=first,
                       same_band_ar_difference=first_difference(batch_ar, row["outputs"]),
                       prefill_chunks=dict(prefill), noncanonical_chunk_requests=sorted(broken))
            report["samples"].append(row)
            save()
            print("C8 fixed prefill", keep_fixed, mode, "split requests", len(broken),
                  "first difference", first, "tok/s", round(row["tok_s"], 2), flush=True)
    finally:
        runner._execute, runner._run_batch, runner._propose = execute, speculative, propose

    report["isolated_chunk_replay"] = run_chunk_replay(runner, prompts, canonical)
    save()
