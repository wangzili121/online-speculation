"""Run paired refill traces with the common GDN prefill repair in all three arms."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

from benchmark_helpers import first_difference, run, sha256, write_json
from compare_native import make_prompts, wait_retirement
from phase_profile import instrument
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine


# Keep full model execution for each proposal before substituting token IDs.
REPLAY = {"low": (3, 4, 4, 4), "near": (4, 4, 5, 4, 6, 6, 6), "high": (6, 7)}
CONCURRENCIES = (1, 2, 3, 4, 8, 32)


def echo_draft(runner, prompts, oracle, pattern):
    propose = runner._propose
    references = {tuple(prompt): (index, output) for index, (prompt, output)
                  in enumerate(zip(prompts, oracle, strict=True))}
    assert len(references) == len(prompts)
    rounds = Counter()

    def replay(batch, **kwargs):
        actual = propose(batch, **kwargs)
        result = []
        for (slot, count), (tokens, law) in zip(batch, actual, strict=True):
            assert law is None and len(tokens) == count
            index, output = references[tuple(slot.request.prompt_ids)]
            request = slot.request.request_id
            keep = min(count, pattern[(index + rounds[request]) % len(pattern)])
            rounds[request] += 1
            start = slot.generated_count
            accepted = output[start:start + keep]
            if keep < count:
                rejected = (output[start + keep] + 1) % 248320
                accepted = [*accepted, rejected, *tokens[keep + 1:]]
            result.append((accepted, None))
        return result

    return replay


def main():
    mode = sys.argv[1]
    config = ServingConfig.from_env()
    engine = InferenceEngine(config)
    all_prompts = make_prompts(engine.tokenizer)
    identity = {
        "host": os.environ["BENCHMARK_NODE"],
        "cards": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        "tp": 2,
        "config": sha256(config.model_root / "config.json"),
        "weights_index": sha256(config.model_root / "model.safetensors.index.json"),
        "prompts": hashlib.sha256(json.dumps(all_prompts).encode()).hexdigest(),
        "source": Path("optimized-sha" if mode == "orthrus" else "native-sha").read_text().strip(),
        "max_live": 32,
        "budget": 1024,
        "per_request_prefill": 32,
        "temperature": 0,
    }
    report = {"identity": identity, "mode": mode, "samples": [], "complete": False}
    output = Path(f"{mode}-phase-profile.json")
    ar_rows = {}
    if mode != "ar":
        baseline = json.loads(Path("ar-phase-profile.json").read_text())
        assert baseline["complete"]
        assert all(value == baseline["identity"][key] for key, value in identity.items() if key != "source")
        ar_rows = {row["concurrency"]: row["outputs"] for row in baseline["samples"]}
    engine.start()
    try:
        runner = engine.runner
        if mode == "orthrus":
            runner._prefer_m1024_wide = False
        target, _, decisions = instrument(runner, mode)
        propose = getattr(runner, "_propose", None)
        for concurrence in CONCURRENCIES:
            prompts = all_prompts[:(40 if concurrence == 32 else max(4, concurrence * 2))]
            limit = 128 if concurrence == 32 else 64
            oracle = ar_rows.get(concurrence)
            run(engine, prompts[:concurrence], concurrence, 8)
            wait_retirement(runner)
            patterns = ("real", "near", "low", "high") if mode == "orthrus" else ("baseline",)
            for name in patterns:
                print("Begin", mode, concurrence, name, flush=True)
                target.clear()
                decisions.clear()
                if name in REPLAY:
                    runner._propose = echo_draft(runner, prompts, oracle, REPLAY[name])
                try:
                    result = run(engine, prompts, concurrence, limit, rolling=True)
                    wait_retirement(runner)
                finally:
                    if mode == "orthrus":
                        runner._propose = propose
                row = dict(result, pattern=name, requests=len(prompts), output_limit=limit)
                row["first_difference"] = first_difference(oracle, row["outputs"]) if oracle is not None else None
                if mode != "ar":
                    del row["outputs"]
                stats = row["stats"]
                row["accepted_per_round"] = stats["accepted"] / stats["rounds"] if stats.get("rounds") else None
                row["target_shapes"] = [
                    dict(path=kind, prefill_requests=p, prefill_rows=pr, decode_requests=d, decode_rows=dr,
                         shape=shape, calls=values[0], total_ns=values[1], worker_ns=values[2])
                    for (kind, p, pr, d, dr, shape), values in sorted(target.items())
                ]
                row["target_routes"] = {f"top1_{pick}_projection_{proj}": calls
                                        for (pick, proj), calls in decisions.items()}
                report["samples"].append(row)
                write_json(output, report)
                print("Result", mode, concurrence, name, round(row["tok_s"], 3), row["accepted_per_round"],
                      row["first_difference"], flush=True)
    finally:
        engine.stop()
    report["complete"] = True
    write_json(output, report)
