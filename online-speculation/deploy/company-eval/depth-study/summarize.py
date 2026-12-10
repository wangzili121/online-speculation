"""Summarize matched, naturally stopped single-request GSM8K runs."""

import json


def load(path):
    return json.loads(path.read_text())


def measure(report):
    cases = report["cases"]
    if not report["complete"] or len(cases) != report["identity"]["requests"]:
        raise ValueError("All matching runs must be complete")
    rounds = sum(case["decode_rounds"] for case in cases)
    if not rounds:
        raise ValueError("Missing observed decode rounds")
    tokens = sum(len(case["outputs"]) for case in cases)
    wall = sum(case["wall_ns"] for case in cases)
    first = sum(case["ttft_ns"] for case in cases)
    decode = wall - first
    accepted = sum(case["stats"]["accepted"] for case in cases)
    runner = sum(case["decode_runner_ns"] for case in cases)
    depth = report["depth"]
    draft = sum(case["stats"].get("draft_ns", 0) for case in cases)
    verify = sum(case["stats"].get("verify_ns", 0) - case.get("prefill_verify_ns", 0) for case in cases)
    restore = sum(case["stats"].get("restore_ns", 0) for case in cases)
    verify_calls = sum(case["stats"].get("verify_calls", 0) for case in cases)
    draft_rounds = sum(case["stats"].get("rounds", 0) for case in cases)
    if depth and not 0 < draft_rounds <= verify_calls:
        raise ValueError(f"Missing draft verification at depth {depth}")
    return dict(label=f"Orthrus {depth}" if depth else "MTP3", depth=depth, requests=len(cases),
                output_tokens=tokens, eos=sum(case["finish"] == "stop" for case in cases),
                rounds=rounds, draft_rounds=draft_rounds if depth else None,
                verify_calls=verify_calls if depth else None, accepted_per_round=accepted/rounds,
                emitted_after_first_per_round=(tokens-len(cases))/rounds,
                draft_ms=draft/rounds/1e6 if depth else None,
                verify_ms=verify/rounds/1e6 if depth else None,
                restore_ms=restore/rounds/1e6 if depth else None,
                decode_runner_ms=runner/rounds/1e6, decode_wall_ms=decode/rounds/1e6,
                wall_tok_s=tokens/(wall/1e9), wall_ns=wall, ttft_ns=first, decode_ns=decode,
                emitted_minus_accepted_per_round=(tokens - len(cases) - accepted)/rounds,
                mismatched_requests=sum(case.get("same_as_mtp3") is False for case in cases))


def matched_threshold(baseline, orth):
    # Hold each arm's measured request-start cost and decode-round cost fixed.
    wall_budget = orth["output_tokens"] / baseline["wall_tok_s"] * 1e9
    decode_budget = wall_budget - orth["ttft_ns"]
    if orth["mismatched_requests"] or decode_budget <= 0:
        return None
    emitted = ((orth["output_tokens"] - orth["requests"])
               * orth["decode_ns"] / orth["rounds"] / decode_budget)
    return emitted - orth["emitted_minus_accepted_per_round"]
