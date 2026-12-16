"""Print paired timing columns from a TP4 SSE summary.csv."""

import argparse
import csv
import sys
from pathlib import Path


def per_request_round(row, stage):
    nanos = row.get(f"orthrus_{stage}_ns")
    rounds = row.get("orthrus_rounds")
    if not nanos or not rounds or float(rounds) <= 0:
        return "—"
    return f"{float(nanos) / float(rounds) / 1e6:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    columns = ("output_tokens", "ttft_ms_mean", "ttft_ms_p95", "tpot_ms_mean", "tpot_ms_p95")
    with args.summary.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        timing = [f"{arm}_{item}" for arm in ("mtp3", "orthrus") for item in columns]
        headings = ["dataset", "concurrency", *timing, "orthrus_rounds",
                    "orthrus_draft_ns", "orthrus_verify_ns"]
        if not set(headings) <= set(reader.fieldnames or []):
            parser.error("Missing TP4 timing columns or no completed measurements")
        writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
        writer.writerow([*headings, "draft_ms_per_request_round", "verify_ms_per_request_round"])
        for row in reader:
            writer.writerow([*(row[name] or "—" for name in headings),
                             per_request_round(row, "draft"), per_request_round(row, "verify")])


if __name__ == "__main__":
    main()
