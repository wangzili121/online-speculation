"""Summarize the 4K single-request comparison from its per-request JSON."""

import json
from pathlib import Path
from statistics import median
import sys


def summarize(rows):
    count = len(rows)
    elapsed = sum(x["elapsed_ns"] for x in rows)
    tokens = sum(len(x["tokens"]) for x in rows)
    rounds = sum(x["stats"]["rounds"] for x in rows)
    draft = sum(x["stats"]["draft_ns"] for x in rows)
    verify = sum(x["stats"]["verify_ns"] for x in rows)
    accepted = sum(x["stats"]["accepted"] for x in rows)
    checks = sum(x["stats"]["verify_calls"] for x in rows)
    committed = sum(x["committed_in_spec_rounds"] for x in rows)
    return {
        "requests": count,
        "output_tokens": tokens,
        "output_lengths": [len(x["tokens"]) for x in rows],
        "cap_hits": sum(len(x["tokens"]) == x["cap"] for x in rows),
        "tok_s": tokens * 1e9 / elapsed,
        "ttft_median_ms": median(x["ttft_ms"] for x in rows),
        "tpot_median_ms": median(x["tpot_ms"] for x in rows),
        "draft_ms_round": draft / rounds / 1e6 if rounds else None,
        "verify_ms_round": verify / rounds / 1e6 if rounds else None,
        "draft_accepted_per_round": accepted / rounds if rounds else None,
        "committed_per_round": committed / rounds if rounds else None,
        "verify_calls_per_round": checks / rounds if rounds else None,
    }


def main(path):
    report = json.loads(Path(path).read_text())
    groups = {}
    for x in report["rows"]:
        workload = "sampler-ab" if x["name"] == "sampling-host-ab" else (
            "native-deepspec-prompt" if x["temperature"] else "context-parity")
        label = (workload, x["width"], x["optimized"], x.get("fast_sampler", False))
        groups.setdefault(label, []).append(x)
    result = {
        "complete": report["complete"],
        "errors": report["errors"],
        "mismatches": report["mismatches"],
        "cases": {"-".join(map(str, label)): summarize(rows) for label, rows in groups.items()},
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
