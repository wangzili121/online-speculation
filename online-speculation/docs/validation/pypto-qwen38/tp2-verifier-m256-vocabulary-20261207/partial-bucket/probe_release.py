"""Check default partial verifier fusion together with fixed prefill."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from benchmark_helpers import first_difference, run, sha256, write_json
from compare_native import make_prompts, track_slots, wait_retirement
from matched_matrix import REPLAY, echo_draft
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
from serving.orthrus.runner import OrthrusRunner


def main():
    config = ServingConfig.from_env()
    engine = InferenceEngine(config)
    assert engine.scheduler._preserve_prefill_chunks
    cap = config.long_prefill_token_threshold
    all_prompts = make_prompts(engine.tokenizer)
    prompts = all_prompts[:40]
    path = Path("orthrus-aligned-state.json")
    report = {
        "source": Path("release-sha").read_text().strip(), "host": os.environ["BENCHMARK_NODE"],
        "cards": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        "config": sha256(config.model_root / "config.json"),
        "weights_index": sha256(config.model_root / "model.safetensors.index.json"),
        "head_manifest": sha256(config.orthrus_head / "manifest.json"),
        "prompts": hashlib.sha256(json.dumps(all_prompts).encode()).hexdigest(),
        "budget": config.max_num_batched_tokens, "per_request_prefill": cap,
        "samples": [], "complete": False,
    }
    references = Path("../target-aligned-pair-native")
    ar, mtp = [json.loads((references / f"{mode}-phase-profile.json").read_text())
               for mode in ("ar", "mtp3")]
    for source in (ar, mtp):
        assert source["complete"]
        assert all(report[key] == source["identity"][key] for key in (
            "host", "cards", "config", "weights_index", "prompts", "budget", "per_request_prefill"))
    assert all(sample["first_difference"] is None for sample in mtp["samples"])
    truth = ar["samples"][0]["outputs"]

    engine.start()
    runner = engine.runner
    assert isinstance(runner, OrthrusRunner) and runner.compact_verify_capacity == 32
    propose = runner._propose
    admissions, launches, counts, phase_ns = track_slots(runner)
    execute = runner._execute
    positions = {}
    prompt_indices = {tuple(p): index for index, p in enumerate(prompts)}
    fused_routes = Counter()
    call = runner._worker_call
    active = 0

    def collect_prefill(kind, slots, sequences, starts, previous=None, snapshot_mode=0, fused=False):
        nonlocal active
        if kind == "target":
            for slot, values, start in zip(slots, sequences, starts, strict=True):
                if slot.phase == "prefill":
                    index = prompt_indices[tuple(slot.request.prompt_ids)]
                    positions.setdefault(index, []).append((start, len(values)))
            if snapshot_mode == 2:
                active = len(slots)
        try:
            return execute(kind, slots, sequences, starts, previous, snapshot_mode, fused)
        finally:
            active = 0

    def collect_fusion(method, *args, **kwargs):
        if (active and method == "run" and args[0] is runner.programs["target"]
                and int(args[-1]) == 3):
            fused_routes[active] += 1
        return call(method, *args, **kwargs)

    runner._execute = collect_prefill
    runner._worker_call = collect_fusion

    def measure(label, concurrency):
        positions.clear()
        admissions.clear()
        launches.clear()
        phase_ns.clear()
        fused_routes.clear()
        counts["peak_live"] = 0
        result = run(engine, prompts, concurrency, 128, rolling=True)
        wait_retirement(runner)
        assert len(admissions) == len(prompts) and counts["peak_live"] == concurrency
        assert len(admissions) - len(set(admissions)) >= len(prompts) - 32
        assert fused_routes[concurrency] > 0, fused_routes
        assert set(positions) == set(range(len(prompts)))
        assert all(positions[i] == [(start, min(cap, len(p) - start))
                                    for start in range(0, len(p), cap)]
                   for i, p in enumerate(prompts))
        result.update(mode=label, peak_live=counts["peak_live"], slots_reused=len(admissions)-len(set(admissions)),
                      verifier_dispatches=dict(launches), phase_ns=dict(phase_ns),
                      fused_routes=dict(fused_routes))
        return result

    try:
        for concurrency, label in ((24, "near"), (31, "real")):
            runner._propose = echo_draft(runner, prompts, truth, REPLAY["near"]) if label == "near" else propose
            sample = measure(label, concurrency)
            sample["first_difference"] = first_difference(truth, sample.pop("outputs"))
            sample["accepted_per_round"] = sample["stats"]["accepted"] / sample["stats"]["rounds"]
            report["samples"].append(sample)
            write_json(path, report)
            print("Partial vocabulary release", concurrency, label, sample["tok_s"],
                  sample["first_difference"], dict(fused_routes), flush=True)
            assert sample["first_difference"] is None
        report["complete"] = True
        write_json(path, report)
    finally:
        engine.stop()
