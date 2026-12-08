"""Summarize clean fixed-length requests and their paired target output."""
import argparse
import json
from pathlib import Path
from statistics import median


def row_summary(row):
    stats = row["stats"]
    rounds = stats["rounds"]
    return dict(
        tok_s=sum(len(reply["tokens"]) for reply in row["responses"]) * 1e9 / row["elapsed_ns"],
        ttft_ms=median(reply["ttft_ms"] for reply in row["responses"]),
        tpot_ms=median(reply["tpot_ms"] for reply in row["responses"]),
        target_rounds=stats["verify_calls"],
        draft_ms_per_request_round=stats["draft_ns"] / rounds / 1e6 if rounds else None,
        restore_ms_per_request_round=stats["restore_ns"] / rounds / 1e6 if rounds else None,
        accepted_per_round=stats["accepted"] / rounds if rounds else None,
    )


def summarize(run):
    grouped = {}
    for row in run["rows"]:
        scenario = f'C{row["requests"]}-I{row["input_tokens"]}'
        options = f'v{row["verify_rows"]}'
        if row.get("compact_top1"):
            options += "-compact"
        if row.get("optimized_attention"):
            options += "-attention"
        grouped.setdefault(scenario, {})[options] = row
    result = {}
    for case, arms in grouped.items():
        result[case] = {key: row_summary(value) for key, value in arms.items()}
        if "v0" not in arms:
            continue
        ar = [r["tokens"] for r in arms["v0"]["responses"]]
        for name, row in arms.items():
            summary = result[case][name]
            summary["greedy_equal_ar"] = all(
                tokens == r["tokens"] for tokens, r in zip(ar, row["responses"], strict=True))
            summary["vs_ar_pct"] = 100 * (summary["tok_s"] / result[case]["v0"]["tok_s"] - 1)
    return dict(complete=run["complete"], context=run["context"], capacity=run["capacity"],
                physical_cards=run["physical_cards"], mismatches=run["mismatches"], cases=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.raw.read_text())), indent=2))
