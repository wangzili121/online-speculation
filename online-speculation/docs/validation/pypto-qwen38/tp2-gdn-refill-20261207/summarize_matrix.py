"""Summarize same-pair measured crossover brackets and phase times."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def load_reports(root):
    reports = {}
    for role in ("ar", "mtp3", "orthrus"):
        path = root / f"{role}-phase-profile.json"
        if path.is_file():
            reports[role] = json.loads(path.read_text())
    first = reports.get("ar")
    if first is None:
        raise ValueError("The run must include its own ordinary target baseline")
    for role, report in reports.items():
        for key, value in report["identity"].items():
            if key != "source" and value != first["identity"][key]:
                raise ValueError(f"Run identity differs for {role} field {key}")
    return reports


def phase_ms(row):
    totals = defaultdict(float)
    for call in row["target_shapes"]:
        if call["path"] == "ordinary":
            if call["prefill_requests"] and call["decode_requests"]:
                phase = "mixed"
            elif call["prefill_requests"]:
                phase = "prefill"
            else:
                phase = "decode"
        else:
            phase = call["path"]
        totals[phase] += call["worker_ns"] / 1e6
    totals["draft_wall"] = row["stats"].get("draft_ns", 0) / 1e6
    totals["restore_wall"] = row["stats"].get("restore_ns", 0) / 1e6
    return {name: round(time, 2) for name, time in totals.items()}


def crossing(points, baseline):
    # Keep the observations as data. Only estimate within a measured bracket.
    if baseline is None or baseline["first_difference"] is not None or not points:
        return None
    target = baseline["tok_s"]
    ordered = sorted(points, key=lambda x: x["accepted"])
    brackets = []
    for lo, hi in zip(ordered, ordered[1:]):
        if lo["tok_s"] < target <= hi["tok_s"] and hi["accepted"] > lo["accepted"]:
            fraction = (target - lo["tok_s"]) / (hi["tok_s"] - lo["tok_s"])
            brackets.append({
                "tokens_per_round_estimate": lo["accepted"] + fraction * (hi["accepted"] - lo["accepted"]),
                "endpoints": [lo, hi],
            })
    return {
        "baseline_tok_s": target,
        "lowest_observed_win": next((p for p in ordered if p["tok_s"] > target), None),
        "measured_brackets": brackets,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", type=Path, default=Path("."))
    args = parser.parse_args()
    reports = load_reports(args.root)
    by_concurrency = defaultdict(dict)
    for role, report in reports.items():
        for row in report["samples"]:
            concurrency = row["concurrency"]
            trials = by_concurrency[concurrency].setdefault(role, {})
            trials[row["pattern"]] = {
                **{name: row[name] for name in ("tok_s", "requests", "output_limit", "first_difference")},
                "accepted": row["accepted_per_round"],
                "stage_ms": phase_ms(row),
            }
    for entry in by_concurrency.values():
        reference = entry.get("ar", {}).get("baseline")
        native = entry.get("mtp3", {}).get("baseline")
        matched = [
            {"pattern": name, "accepted": row["accepted"], "tok_s": row["tok_s"]}
            for name,row in entry.get("orthrus", {}).items()
            if name != "real" and row["accepted"] is not None and row["first_difference"] is None
            and reference is not None and (row["requests"], row["output_limit"])
            == (reference["requests"], reference["output_limit"])
        ]
        if native is not None and reference is not None:
            if (native["requests"], native["output_limit"]) != (reference["requests"], reference["output_limit"]):
                raise ValueError("MTP3 used a different request stream")
        entry["crossover"] = crossing(matched, native)
    output = {"complete": len(reports) == 3 and all(r["complete"] for r in reports.values()),
              "identity": {role: report["identity"] for role,report in reports.items()},
              "concurrencies": by_concurrency}
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
