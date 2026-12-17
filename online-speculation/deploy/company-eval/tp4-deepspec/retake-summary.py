"""Compare the revised overnight runs with their original measurements."""
import argparse
import csv
import json
from pathlib import Path
import sys

from retake_baseline import comparable
import kv_audit


def read(path):
    return json.loads(path.read_bytes())


def fmt(value):
    return "—" if value in (None, "") else f"{float(value):.2f}"


def pct(new, old):
    return None if new in (None, "") or old in (None, "") or not float(old) else (float(new) / float(old) - 1) * 100


def summary(path):
    if not path.is_file():
        return {}
    with path.open(newline="") as handle:
        return {(row["dataset"], row["concurrency"]): row for row in csv.DictReader(handle)}


def partial_summary(folder, dataset, concurrency):
    # A stopped overnight stage can contain complete atomic cell reports without its final CSV.
    paths = [folder / arm / dataset / f"c{concurrency}.json" for arm in ("mtp3", "orthrus")]
    if not all(path.is_file() for path in paths):
        return {}
    base, orth = (read(path) for path in paths)
    fixture = read(folder / "fixture.json")
    rows = fixture["rows"][dataset]
    row = dict(concurrency=int(concurrency))
    for name, result in (("mtp3", base), ("orthrus", orth)):
        if (result["provenance"]["dataset"] != dataset
                or result["provenance"]["concurrency"] != int(concurrency)
                or [(r["id"], r["prompt_tokens"]) for r in result["requests"]]
                != [(r["id"], len(r["tokens"])) for r in rows]):
            return {}
        row.update({f"{name}_{k}": v for k, v in result["summary"].items()})
    kv_audit.audit(row, base, orth, rows)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("suite", "dataset", "concurrency", "width", "MTP3_tok/s", "Orthrus_tok/s",
                     "vs_MTP3_pct", "95a857a_tok/s", "vs_95a857a_pct",
                     "MTP3_accept/round", "Orthrus_accept/round", "95a857a_accept/round",
                     "MTP3_TTFT_ms", "Orthrus_TTFT_ms", "MTP3_ITL_ms", "Orthrus_ITL_ms", "status"))
    keys = ("mtp3_draft_accepted_per_round", "orthrus_draft_accepted_per_round")
    latency = ("mtp3_ttft_ms_mean", "orthrus_ttft_ms_mean", "mtp3_itl_ms_mean", "orthrus_itl_ms_mean")
    for folder in sorted(args.current.glob("*/*/w*/*/c*")):
        if not all((folder / name).is_file() for name in ("core-profile.json", "fixture.json", "head-conversion.json", "cpuset.txt")):
            continue
        p = read(folder / "core-profile.json")
        previous = args.previous / folder.relative_to(args.current)
        old = {}
        old_matched = False
        if all((previous / name).is_file() for name in ("core-profile.json", "fixture.json", "head-conversion.json", "cpuset.txt")):
            if (comparable(read(previous / "core-profile.json")) == comparable(p)
                    and (previous / "fixture.json").read_bytes() == (folder / "fixture.json").read_bytes()
                    and (previous / "head-conversion.json").read_bytes() == (folder / "head-conversion.json").read_bytes()
                    and (previous / "cpuset.txt").read_bytes() == (folder / "cpuset.txt").read_bytes()):
                old_matched = True
                old = summary(previous / "summary.csv")
        rows = summary(folder / "summary.csv")
        plan = folder / "kv-effective.json"
        if not plan.is_file():
            plan = folder / "kv-plan.json"
        if not plan.is_file():
            continue
        for cell, info in read(plan).items():
            dataset, concurrency = cell.rsplit("/c", 1)
            row = rows.get((dataset, concurrency), {})
            historical = old.get((dataset, concurrency), {})
            if not historical and old_matched:
                historical = partial_summary(previous, dataset, concurrency)
            valid = row.get("resource_status") == "PASS"
            baseline = row.get("mtp3_tok_s")
            current = row.get("orthrus_tok_s")
            prior = historical.get("orthrus_tok_s")
            if row:
                status = row.get("resource_status", "") + " " + row.get("resource_notes", "")
            elif info["status"] == "SKIPPED_KV":
                status = f"SKIPPED_KV {info['reason']} ({info['required_tokens']}/{info['budget']})"
            else:
                status = "PENDING"
            old_gain = pct(current, prior) if valid and historical.get("resource_status") == "PASS" else None
            writer.writerow((p["suite"], dataset, concurrency, f"W{p['cap']+1}" + ("-dual" if p["dual"] else ""),
                             fmt(baseline), fmt(current), fmt(row.get("orthrus_vs_mtp3_pct") if valid else None),
                             fmt(prior), fmt(old_gain), *(fmt(row.get(k)) for k in keys),
                             fmt(historical.get(keys[1])), *(fmt(row.get(k)) for k in latency), status.strip()))


if __name__ == "__main__":
    main()
