"""Compare complete, paired K16 sublayer ablations."""

import csv
import json
from pathlib import Path
import sys


def totals(rows):
    if not rows or any(row["ar_first_mismatch"] is not None for row in rows):
        raise ValueError("Expected complete greedy matches")
    n = sum(row["output_tokens"] for row in rows)
    decoded = n - len(rows)
    wall = sum(row["wall_ns"] for row in rows)
    rounds = sum(row["stats"]["decode_request_rounds"] for row in rows)
    drafts = sum(row["stats"]["rounds"] for row in rows)
    if min(wall, rounds, drafts, decoded) <= 0:
        raise ValueError("No measured speculative rounds")
    ms = lambda key, count: sum(row["stats"][key] for row in rows) / count / 1e6
    engines = sum(row["stats"]["verify_calls"] for row in rows)
    return dict(requests=len(rows), tokens=n, e2e_tok_s=n * 1e9 / wall,
                committed_per_decode_round=decoded / rounds,
                accepted_per_draft_round=sum(row["stats"]["accepted"] for row in rows) / drafts,
                draft_ms_per_round=ms("draft_ns", drafts), verify_ms_per_round=ms("verify_ns", drafts),
                decode_ms_per_round=ms("decode_round_ns", rounds),
                decode_ms_per_token=ms("decode_round_ns", decoded),
                verify_calls_per_draft_round=engines / drafts)


def compare(root):
    reports = [json.loads(path.read_text()) for path in sorted(root.glob("*/arm.json"))]
    complete = [r for r in reports if r["complete"]]
    base = next((r for r in complete if r["overlay"]["arm"] == "base"), None)
    if base is None:
        raise ValueError("No completed base arm")
    identity = ("source_pins", "image_id", "physical_devices", "host", "head_hashes",
                "cap", "context", "verify_rows", "one_pass", "reference_report_sha256", "workload_sha256")
    results = []
    for report in complete:
        if any(report[key] != base[key] for key in identity) or report["datasets"].keys() != base["datasets"].keys():
            raise ValueError("Candidate has a different benchmark identity")
        for dataset, rows in report["datasets"].items():
            baseline = base["datasets"][dataset]
            paired = lambda rs: [(r["id"], r["input_tokens"], r["output_tokens"]) for r in rs]
            if paired(rows) != paired(baseline):
                raise ValueError(f"Unpaired requests for {dataset}")
            metrics, ref = totals(rows), totals(baseline)
            results.append(dict(dataset=dataset, arm=report["overlay"]["arm"], **metrics,
                                e2e_vs_base_pct=100 * (metrics["e2e_tok_s"] / ref["e2e_tok_s"] - 1),
                                draft_vs_base_pct=100 * (metrics["draft_ms_per_round"] / ref["draft_ms_per_round"] - 1),
                                accepted_delta=metrics["accepted_per_draft_round"] - ref["accepted_per_draft_round"]))
    with (root / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(root / "comparison.csv")


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
