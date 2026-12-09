"""Summarize matched single-request measurements in Markdown."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys


def measurements(path):
    report = json.loads(Path(path).read_text())
    assert report["complete"] and not report["mismatches"], path
    groups = defaultdict(lambda: defaultdict(list))
    sampled = []
    for row in report["rows"]:
        if row["temperature"]:
            sampled.append(row)
            continue
        groups[row["input_tokens"]][row["mode"]].append(row)
    print(f"Context {report['context']}, {report['cards']}, n={len(report['rows'])}, "
          f"{report['proposal_checks']} proposal comparisons, {len(sampled)} sampled rows")
    print("| Input | AR tok/s | E2E tok/s before → after | TPOT ms before → after | Draft ms/round before → after |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    for length, arms in groups.items():
        def measure(mode, metric):
            return median(metric(row) for row in arms[mode])

        def throughput(row):
            return row["output_tokens"] * 1e9 / row["elapsed_ns"]

        def draft_time(row):
            return row["stats"]["draft_ns"] / row["stats"]["rounds"] / 1e6

        def compare(metric):
            return " → ".join(f"{measure(mode, metric):.2f}" for mode in ("base", "paired"))

        print(f"| {length} | {measure('ar', throughput):.2f} | {compare(throughput)} | "
              f"{compare(lambda row: row['tpot_ms'])} | {compare(draft_time)} |")
    return report


if __name__ == "__main__":
    for source in sys.argv[1:]:
        measurements(source)
