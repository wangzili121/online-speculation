"""Write matched end-to-end throughput, paired intervals, and per-round costs."""

import csv
import json
from pathlib import Path
import random
import sys

from summarize import load, matched_threshold, measure


def main():
    baseline, *reports = map(Path, sys.argv[1:])
    reference = load(baseline)
    base = measure(reference)
    rng = random.Random(38191)
    rows = []
    for path in reports:
        report = load(path)
        if report["identity"] != reference["identity"]:
            raise ValueError(f"Unmatched measurement: {path}")
        stats = measure(report)
        pairs = [(c["wall_ns"], r["wall_ns"]) for c, r in zip(report["cases"], reference["cases"])
                 if c["outputs"] == r["outputs"]]
        if len(pairs) != len(reference["cases"]) or stats["mismatched_requests"]:
            raise ValueError(f"Output token mismatch: {path}")
        ratios = []
        n = len(pairs)
        for _ in range(5000):
            sample = rng.choices(pairs, k=n)
            ratios.append(sum(b for _, b in sample) / sum(a for a, _ in sample) - 1)
        ratios.sort()
        row = dict(checkpoint=path.stem, draft_depth=report["depth"],
                   training_step=report["head_artifact"].get("training_step"),
                   mtp3_accepted=base["accepted_per_round"], mtp3_decode_wall_ms=base["decode_wall_ms"], mtp3_tok_s=base["wall_tok_s"], orthrus_tok_s=stats["wall_tok_s"],
                   speedup_pct=100*(stats["wall_tok_s"]/base["wall_tok_s"]-1),
                   paired_95_low_pct=100*ratios[125], paired_95_high_pct=100*ratios[4874],
                   accepted=stats["accepted_per_round"], needed=matched_threshold(base, stats),
                   draft_ms=stats["draft_ms"], verify_ms=stats["verify_ms"],
                   decode_wall_ms=stats["decode_wall_ms"],
                   verify_calls_per_draft=stats["verify_calls"] / stats["draft_rounds"], tokens=stats["output_tokens"],
                   eos=stats["eos"], mismatches=stats["mismatched_requests"])
        rows.append(row)
    out = baseline.parent / "comparison.csv"
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
