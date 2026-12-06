"""Qualify the default fixed-prefill scheduler on the wide TP2 serving path."""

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
    report["native_mtp3_tok_s"] = mtp["samples"][0]["tok_s"]
    report["native_source"] = mtp["identity"]["source"]

    engine.start()
    runner = engine.runner
    propose, speculate = runner._propose, runner._run_batch
    admissions, launches, counts, phase_ns = track_slots(runner)
    execute = runner._execute
    positions = {}
    prompt_indices = {tuple(p): index for index, p in enumerate(prompts)}

    def collect_prefill(kind, slots, sequences, starts, previous=None, snapshot_mode=0, fused=False):
        if kind == "target":
            for slot, values, start in zip(slots, sequences, starts, strict=True):
                if slot.phase == "prefill":
                    index = prompt_indices[tuple(slot.request.prompt_ids)]
                    positions.setdefault(index, []).append((start, len(values)))
        return execute(kind, slots, sequences, starts, previous, snapshot_mode, fused)

    runner._execute = collect_prefill

    def measure(label, limit, *, mixed=False):
        positions.clear()
        admissions.clear()
        launches.clear()
        phase_ns.clear()
        counts["peak_live"] = 0
        result = run(engine, prompts, 32, limit, rolling=True, mixed=mixed)
        wait_retirement(runner)
        assert len(admissions) == len(prompts) and counts["peak_live"] == 32
        assert len(admissions) - len(set(admissions)) == len(prompts) - 32
        assert set(positions) == set(range(len(prompts)))
        assert all(positions[i] == [(start, min(cap, len(p) - start))
                                    for start in range(0, len(p), cap)]
                   for i, p in enumerate(prompts))
        result.update(mode=label, peak_live=counts["peak_live"], slots_reused=len(admissions)-len(set(admissions)),
                      verifier_dispatches=dict(launches), phase_ns=dict(phase_ns))
        return result

    try:
        for label in ("real", "near"):
            runner._propose = echo_draft(runner, prompts, truth, REPLAY["near"]) if label == "near" else propose
            sample = measure(label, 128)
            sample["first_difference"] = first_difference(truth, sample.pop("outputs"))
            sample["accepted_per_round"] = sample["stats"]["accepted"] / sample["stats"]["rounds"]
            report["samples"].append(sample)
            write_json(path, report)
            print("Wide release stable prefill", label, sample["tok_s"], sample["first_difference"], flush=True)
            assert sample["first_difference"] is None
        runner._propose = propose
        runner._run_batch = super(OrthrusRunner, runner)._run_batch
        expected = measure("mixed_ordinary", 32, mixed=True)
        runner._run_batch = speculate
        observed = measure("mixed_orthrus", 32, mixed=True)
        report["mixed_first_difference"] = first_difference(expected["outputs"], observed["outputs"])
        report["mixed_rng_exact"] = expected["rng_hashes"] == observed["rng_hashes"]
        report["samples"].extend((expected, observed))
        write_json(path, report)
        assert report["mixed_first_difference"] is None and report["mixed_rng_exact"]
        report["complete"] = True
        write_json(path, report)
    finally:
        engine.stop()
