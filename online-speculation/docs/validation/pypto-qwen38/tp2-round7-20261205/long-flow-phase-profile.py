"""Run same-process scheduling arms and aggregate target work by live row shape."""

from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import os
import sys
from time import monotonic_ns

from benchmark_helpers import first_difference, run, sha256, write_json
from compare_native import make_prompts, wait_retirement
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine


def instrument(runner, native_mtp):
    target = defaultdict(lambda: [0, 0, 0])
    shape = None
    draft = Counter()
    run_kernel = runner._worker_call
    execute = runner._execute

    def worker(method, *args, **kwargs):
        if method != "run" or shape is None:
            return run_kernel(method, *args, **kwargs)
        begin = monotonic_ns()
        result = run_kernel(method, *args, **kwargs)
        shape[0] = tuple(args[1].shape)
        shape[1] += monotonic_ns() - begin
        return result

    def timed(function, name, slots, sequences, invoke):
        nonlocal shape
        previous = shape
        shape = [(), 0]
        begin = monotonic_ns()
        try:
            return invoke()
        finally:
            elapsed = monotonic_ns() - begin
            prefill = [len(seq) for slot, seq in zip(slots, sequences, strict=True) if slot.phase == "prefill"]
            decode = [len(seq) for slot, seq in zip(slots, sequences, strict=True) if slot.phase == "decode"]
            key = (name, len(prefill), sum(prefill), len(decode), sum(decode), shape[0])
            record = target[key]
            record[0] += 1
            record[1] += elapsed
            record[2] += shape[1]
            shape = previous

    def timed_execute(kind, slots, sequences, positions, previous=None, snapshot_mode=0, fused=False):
        key = (kind if kind != "target" else "mtp-mixed" if fused else
               "verify" if snapshot_mode else "ordinary")
        return timed(execute, key, slots, sequences,
                     lambda: execute(kind, slots, sequences, positions, previous, snapshot_mode, fused))

    runner._worker_call = worker
    runner._execute = timed_execute
    if native_mtp:
        fused = runner._execute_fused

        def timed_fused(slots, sequences, positions):
            return timed(fused, "mtp-fused", slots, sequences, lambda: fused(slots, sequences, positions))

        runner._execute_fused = timed_fused
    return target, draft


def replay_proposals(runner, prompts, expected):
    propose = runner._propose
    expected_by_prompt = {tuple(prompt): (i, out)
                          for i, (prompt, out) in enumerate(zip(prompts, expected, strict=True))}

    def install(calls):
        seen = Counter()

        def replay(batch, **kwargs):
            begin = monotonic_ns()
            actual = propose(batch, **kwargs)
            elapsed = monotonic_ns() - begin
            calls[len(batch), "count"] += 1
            calls[len(batch), "ns"] += elapsed
            result = []
            for (slot, number), (tokens, law) in zip(batch, actual, strict=True):
                assert law is None and len(tokens) == number
                index, output = expected_by_prompt[tuple(slot.request.prompt_ids)]
                ordinal = seen[slot.request.request_id]
                seen[slot.request.request_id] += 1
                keep = min(number, 4 if (index + ordinal) % 8 == 0 else 5)
                start = slot.generated_count
                ids = output[start:start + keep]
                if keep < number:
                    ids = [*ids, (output[start + keep] + 1) % 248320, *tokens[keep + 1:]]
                result.append((ids, None))
            return result

        runner._propose = replay

    return install, propose


def configure_policy(scheduler, pattern, original):
    decisions = Counter()
    consecutive = 0

    def choose(*args, **kwargs):
        nonlocal consecutive
        slots = original(*args, **kwargs)
        prefill = [slot for slot in slots if slot.phase == "prefill"]
        decode = [slot for slot in slots if slot.phase == "decode"]
        if not prefill or not decode:
            consecutive = 0
            return slots
        if pattern == "prefill_only":
            chosen = prefill
        elif pattern == "prefill_two" and consecutive < 2:
            chosen = prefill
        elif (pattern == "tail_first" and consecutive < 2
              and max(slot.request.max_tokens - slot.generated_count for slot in decode) <= 24):
            chosen = decode
        else:
            consecutive = 0
            decisions["mix"] += 1
            return slots
        consecutive += 1
        decisions["prefill_only" if chosen is prefill else "verify_only"] += 1
        return chosen

    scheduler._batch_slots = choose
    return decisions


def main():
    mode = sys.argv[1]
    config = ServingConfig.from_env()
    engine = InferenceEngine(config)
    expected = json.loads(Path("ar-long.json").read_text())
    prompts = make_prompts(engine.tokenizer)
    assert expected["complete"]
    identity = dict(expected["identity"])
    assert (identity["tp"], identity["max_live"], identity["budget"], identity["prefill_cap"]) == (2, 32, 1024, 32)
    assert identity["host"] == os.environ["BENCHMARK_NODE"]
    assert identity["model_config_sha256"] == sha256(config.model_root / "config.json")
    assert identity["model_index_sha256"] == sha256(config.model_root / "model.safetensors.index.json")
    assert identity["prompts_sha256"] == hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
    reference_cards = identity["cards"]
    identity["cards"] = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    prompts = prompts[:40]
    reference = expected["samples"][0]["outputs"]
    path = Path(f"{mode}-phase-profile.json")
    report = dict(identity=identity, reference_cards=reference_cards, source=(Path("optimized-sha").read_text().strip()
                  if mode == "orthrus" else Path("../native-sha").read_text().strip()), samples=[])
    engine.start()
    try:
        runner, scheduler = engine.runner, engine.scheduler
        schedule = scheduler._batch_slots
        target, calls = instrument(runner, mode == "mtp3")
        if mode == "orthrus":
            install, propose = replay_proposals(runner, prompts, reference)
            patterns = ("baseline", "prefill_two", "tail_first", "prefill_only", "baseline")
        else:
            patterns = ("baseline",)
        run(engine, prompts[:32], 32, 8)
        wait_retirement(runner)
        for pattern in patterns:
            target.clear()
            calls.clear()
            decisions = configure_policy(scheduler, pattern, schedule)
            if mode == "orthrus":
                install(calls)
            try:
                row = run(engine, prompts, 32, 128, rolling=True)
                wait_retirement(runner)
            finally:
                scheduler._batch_slots = schedule
                if mode == "orthrus":
                    runner._propose = propose
            row["first_difference"] = first_difference(reference, row.pop("outputs"))
            row["pattern"] = pattern
            row["policy_events"] = dict(decisions)
            row["accepted_per_round"] = (
                row["stats"]["accepted"] / row["stats"]["rounds"] if mode == "orthrus" else None)
            row["target_shapes"] = [
                dict(path=k, prefill_requests=p, prefill_rows=pr, decode_requests=d, decode_rows=dr,
                     shape=s, calls=v[0], total_ns=v[1], worker_ns=v[2])
                for (k, p, pr, d, dr, s), v in sorted(target.items())
            ]
            row["draft_shapes"] = [{"requests": size, "calls": calls[size, "count"], "total_ns": calls[size, "ns"]}
                                   for size in sorted({size for size, _ in calls})]
            report["samples"].append(row)
            write_json(path, report)
            print("phase", mode, pattern, round(row["tok_s"], 2), row["accepted_per_round"],
                  row["policy_events"], row["first_difference"], flush=True)
            assert row["first_difference"] is None, (pattern, row["first_difference"])
    finally:
        engine.stop()
    report["complete"] = True
    write_json(path, report)
