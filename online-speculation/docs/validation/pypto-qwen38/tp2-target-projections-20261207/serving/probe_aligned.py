"""Validate the deployable Orthrus path against same-pair corrected native AR."""

import hashlib
import json
import os
from pathlib import Path
from benchmark_helpers import first_difference, run, sha256, write_json
from compare_native import make_prompts, wait_retirement
from matched_matrix import REPLAY, echo_draft
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
from state_probe_aligned import check_high_slot_rollback


def main():
    config = ServingConfig.from_env()
    engine = InferenceEngine(config)
    all_prompts = make_prompts(engine.tokenizer)
    prompts = all_prompts[:40]
    state_prompts = all_prompts[:32]
    longest = max(state_prompts, key=len)
    state_prompts = [p if len(p) >= 264 else [*p, *longest[len(p):264]] for p in state_prompts]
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
        state_file = Path("paired-target-state-only.json")
        if state_file.is_file():
            previous = json.loads(state_file.read_text())
            assert previous["complete"]
            assert all(previous[field] == evidence[field] for field in ("source", "config", "weights_index"))
            evidence["cross_page"] = previous["cases"]
            evidence["cross_page_cards"] = previous["identity"]["cards"]
        else:
            evidence["cross_page"] = check_high_slot_rollback(runner, state_prompts)
            evidence["cross_page_cards"] = evidence["cards"]
        write_json(run_file,evidence)
        print("Aligned full 32 states and next logits agree across the page",flush=True)
        patterns = {"real": None, "near": REPLAY["near"], "high": REPLAY["high"], "all_candidates": (7,)}
        for label, pattern in patterns.items():
            if pattern:
                runner._propose = echo_draft(runner, prompts, truth, pattern)
            try:
                row = run(engine, prompts, 32, 128, rolling=True)
                wait_retirement(runner)
            finally:
                runner._propose = propose
            changed = first_difference(truth, row.pop("outputs"))
            row.update(pattern=label, first_difference=changed,
                       accepted_per_round=row["stats"]["accepted"]/row["stats"]["rounds"])
            evidence["samples"].append(row)
            write_json(run_file,evidence)
            print("Release target",label,row["tok_s"],row["accepted_per_round"],changed,flush=True)
            assert changed is None
    finally:
        engine.stop()
    evidence["baseline_mtp3"] = mtp["samples"][0]["tok_s"]
    evidence["complete"] = True
    write_json(run_file,evidence)
