"""Validate the deployable Orthrus path against same-pair corrected native AR."""

import hashlib
import json
import os
from pathlib import Path
from benchmark_helpers import first_difference, run, sha256, write_json
from compare_native import make_prompts, wait_retirement
from matched_matrix import REPLAY, echo_draft
from phase_profile import instrument
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine


def main():
    config = ServingConfig.from_env()
    engine = InferenceEngine(config)
    all_prompts = make_prompts(engine.tokenizer)
    prompts = all_prompts[:40]
    run_file = Path("orthrus-aligned-state.json")
    evidence = {
        "source": Path("release-sha").read_text().strip(), "host": os.environ["BENCHMARK_NODE"],
        "cards": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        "config": sha256(config.model_root / "config.json"),
        "weights_index": sha256(config.model_root / "model.safetensors.index.json"),
        "head_manifest": sha256(config.orthrus_head / "manifest.json"),
        "prompts": hashlib.sha256(json.dumps(all_prompts).encode()).hexdigest(),
        "budget": config.max_num_batched_tokens, "per_request_prefill": config.long_prefill_token_threshold,
        "complete": False, "samples": [],
    }
    native = Path("../target-aligned-pair-native")
    ar, mtp = [json.loads((native/f"{mode}-phase-profile.json").read_text()) for mode in ("ar","mtp3")]
    for run_report in (ar,mtp):
        assert run_report["complete"]
        assert all(evidence[field] == run_report["identity"][field] for field in (
            "host","cards","config","weights_index","prompts","budget","per_request_prefill")
        )
    assert all(row["first_difference"] is None for row in mtp["samples"])
    truth = ar["samples"][0]["outputs"]

    engine.start()
    try:
        runner = engine.runner
        propose = runner._propose
        _, _, routes = instrument(runner, "orthrus")
        qualification = json.loads(Path("verifier-vocab-qualification.json").read_text())
        assert qualification["complete"] and qualification["mixed_tokens_and_rng_exact"]
        assert qualification["source"].startswith("a700700")
        assert qualification["config"] == evidence["config"]
        assert qualification["index"] == evidence["weights_index"]
        assert qualification["head_manifest"] == evidence["head_manifest"]
        qualified = qualification["cross_page"]
        assert all(case["verifier_decisions_exact"] and all(case["next_logits_exact"])
                   and all(all(value.values()) for value in case["state_exact"]) for case in qualified)
        evidence["cross_page_qualification"] = {
            "candidate": qualification["source"], "cards": qualification["cards"],
            "candidate_to_release_sha256": sha256("qualification-to-release.diff"),
        }
        write_json(run_file, evidence)
        patterns = {"real": None, "near": REPLAY["near"], "high": REPLAY["high"], "all_candidates": (7,)}
        for label, pattern in patterns.items():
            routes.clear()
            if pattern:
                runner._propose = echo_draft(runner, prompts, truth, pattern)
            try:
                row = run(engine, prompts, 32, 128, rolling=True)
                wait_retirement(runner)
            finally:
                runner._propose = propose
            changed = first_difference(truth, row.pop("outputs"))
            assert routes[3, 13] > 0, routes
            row.update(pattern=label, first_difference=changed,
                       target_routes={f"top1_{top1}_projection_{projection}": count
                                      for (top1, projection), count in routes.items()},
                       accepted_per_round=row["stats"]["accepted"]/row["stats"]["rounds"])
            evidence["samples"].append(row)
            write_json(run_file,evidence)
            print("Release target",label,row["tok_s"],row["accepted_per_round"],changed,flush=True)
            assert changed is None
    finally:
        engine.stop()
    evidence["baseline_mtp3"] = mtp["samples"][0]["tok_s"]
    evidence["baseline_mtp3_source"] = mtp["identity"]["source"]
    evidence["complete"] = True
    write_json(run_file,evidence)
