"""Aggregate matching AR and Orthrus single-request sampling arms."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def summarize(rows):
    seconds = sum(row["elapsed_ns"] for row in rows) / 1e9
    tokens = sum(len(row["tokens"]) for row in rows)
    rounds = sum(row["stats"]["rounds"] for row in rows)
    result = dict(
        requests=len(rows), output_tokens=tokens, elapsed_s=seconds, tok_s=tokens / seconds,
        output_lengths=[len(row["tokens"]) for row in rows],
        finish_reasons=[row["finish_reason"] for row in rows],
    )
    if rounds:
        result.update({
            "rounds": rounds,
            "accepted_candidates_per_round": sum(row["stats"]["accepted"] for row in rows) / rounds,
            "committed_tokens_per_round": sum(row["committed_in_spec_rounds"] for row in rows) / rounds,
            "draft_ms_per_round": sum(row["stats"]["draft_ns"] for row in rows) / rounds / 1e6,
            "verify_ms_per_round": sum(row["stats"]["verify_ns"] for row in rows) / rounds / 1e6,
        })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    run = json.loads(args.raw.read_text())
    if not run["complete"] or run["failures"] or run["repeat_mismatches"]:
        raise ValueError("Incomplete sampling comparison or incorrect repeated output")
    arms = defaultdict(list)
    for row in run["rows"]:
        sampler = "cdf" if row["cdf"] else "torch"
        arms[(row["group"], row["name"], sampler, row["method"])].append(row)
        arms[(row["group"], "all", sampler, row["method"])].append(row)
    summary = {}
    for (scenario, dataset, sampler, method), rows in sorted(arms.items()):
        summary.setdefault(scenario, {}).setdefault(dataset, {}).setdefault(sampler, {})[method] = summarize(rows)
    for datasets in summary.values():
        for samplers in datasets.values():
            for dataset in samplers.values():
                dataset["orthrus_vs_ar_pct"] = (dataset["orthrus"]["tok_s"] / dataset["ar"]["tok_s"] - 1) * 100
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
