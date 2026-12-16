"""Print valid, review and skipped overnight cells as compact TSV."""

import argparse
import csv
import json
from pathlib import Path
import sys


def metric(value):
    return f"{float(value):.2f}" if value not in (None, "") else "—"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    if not root.is_dir():
        parser.error(f"Missing results directory: {root}")
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("suite", "phase", "dataset", "concurrency", "width", "MTP3_tok/s",
                     "Orthrus_tok/s", "gain_pct", "MTP3_accept/round", "Orthrus_accept/round",
                     "MTP3_TTFT_ms", "Orthrus_TTFT_ms", "MTP3_ITL_ms", "Orthrus_ITL_ms", "status"))
    for directory in sorted(root.glob("*/*/w*/*/c*")):
        profile_path = directory / "core-profile.json"
        if not profile_path.is_file():
            continue
        profile = json.loads(profile_path.read_bytes())
        phase = directory.relative_to(root).parts[1]
        width = f"W{profile['cap']+1}" + (" Dual-View" if profile["dual"] else "")
        summary = directory / "summary.csv"
        reported = set()
        if summary.is_file():
            with summary.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    keys = ("mtp3_tok_s", "orthrus_tok_s", "orthrus_vs_mtp3_pct",
                            "mtp3_draft_accepted_per_round", "orthrus_draft_accepted_per_round",
                            "mtp3_ttft_ms_mean", "orthrus_ttft_ms_mean", "mtp3_itl_ms_mean", "orthrus_itl_ms_mean")
                    status = " ".join(filter(None, (row.get("resource_status"), row.get("resource_notes"))))
                    reported.add(f"{row['dataset']}/c{row['concurrency']}")
                    writer.writerow((profile["suite"], phase, row["dataset"], row["concurrency"],
                                     width, *map(lambda key: metric(row.get(key)), keys), status))
        plan = directory / "kv-effective.json"
        if not plan.is_file():
            plan = directory / "kv-plan.json"
        if plan.is_file():
            for cell, entry in json.loads(plan.read_bytes()).items():
                if cell in reported:
                    continue
                dataset, concurrency = cell.rsplit("/c", 1)
                skipped = entry["status"] == "SKIPPED_KV"
                status = (f"SKIPPED_KV {entry['reason']} ({entry['required_tokens']}/{entry['budget']})"
                          if skipped else "PENDING")
                writer.writerow((profile["suite"], phase, dataset, concurrency,
                                 width, *["—"] * 9, status))


if __name__ == "__main__":
    main()
