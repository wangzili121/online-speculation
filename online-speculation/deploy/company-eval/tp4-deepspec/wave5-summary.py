"""Compact cell-level reports for the Wave 5 benchmark matrix."""
import argparse
import csv
import json
from pathlib import Path
import sys


def rows(path):
    if path.is_file():
        with path.open(newline="") as stream:
            yield from csv.DictReader(stream)


def fmt(value):
    return "—" if value in (None, "") else f"{float(value):.2f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous_deep", "overnight"):
        parser.add_argument(name, type=Path)
    parser.add_argument("suite", choices=("longswe", "deepspec", "speed", "agentx"))
    args = parser.parse_args()
    native = (args.root / "wave5-backend.txt").is_file() and (args.root / "wave5-backend.txt").read_text().strip() == "pypto"
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    if native:
        print("Native MTP3: the upstream fused batch-verification fast route is limited to the 8192-start page; legacy TP4_MTP_FUSED_VERIFY remains disabled.", file=sys.stderr)
    writer.writerow(("mode", "dataset", "C", "MTP3_tok/s", "Orthrus_tok/s", "vs_MTP3_pct",
                     "MTP3_TTFT_ms", "Orthrus_TTFT_ms", "MTP3_TPOT_ms", "Orthrus_TPOT_ms",
                     "MTP3_accept", "Orthrus_accept", "MTP3异常/抢占", "Orthrus_capacity_fallback",
                     "Orthrus_KV_wait", "status"))
    fields = ("mtp3_tok_s", "orthrus_tok_s", "orthrus_vs_mtp3_pct",
              "mtp3_ttft_ms_mean", "orthrus_ttft_ms_mean", "mtp3_tpot_ms_mean", "orthrus_tpot_ms_mean",
              "mtp3_draft_accepted_per_round", "orthrus_draft_accepted_per_round", "mtp3_preemptions",
              "orthrus_capacity_fallbacks", "orthrus_decode_grant_stalls")

    def render(path, label):
        done = set()
        for row in rows(path / "summary.csv"):
            status = " ".join(filter(None, (row.get("resource_status"), row.get("resource_notes"))))
            done.add(f"{row['dataset']}/c{row['concurrency']}")
            if native:
                anomalies = {k: row.get(k) for k in ("mtp3_errors","mtp3_cancelled","mtp3_target_replay_mismatches")}
                status += " " + " ".join(f"{k}={fmt(v)}" for k,v in anomalies.items())
                values = [fmt(row.get(k)) for k in fields]
                values[9] = "—" if any(v in (None,"") for v in anomalies.values()) else fmt(sum(float(v) for v in anomalies.values()))
            else:
                values = [fmt(row.get(k)) for k in fields]
            writer.writerow((label, row["dataset"], row["concurrency"], *values, status.strip()))
        plan = path / "kv-effective.json"
        if not plan.is_file():
            plan = path / "kv-plan.json"
        if plan.is_file():
            for cell, entry in json.loads(plan.read_bytes()).items():
                if cell not in done:
                    name, c = cell.rsplit("/c", 1)
                    status = (f"SKIPPED_KV {entry['reason']} ({entry['required_tokens']}/{entry['budget']})"
                              if entry["status"] == "SKIPPED_KV" else "PENDING")
                    writer.writerow((label, name, c, *["—"]*12, status))
    if args.suite == "agentx":
        summaries = sorted((args.root/"agentx").glob("c*/summary.json"))
        if not summaries and (args.root/"agentx"/"summary.json").is_file():
            summaries = [args.root/"agentx"/"summary.json"]
        merged = {"cells": {}, "orthrus_gain_pct": {}}
        for path in summaries:
            part = json.loads(path.read_bytes())
            merged["cells"].update(part["cells"])
            merged["orthrus_gain_pct"].update(part["orthrus_gain_pct"])
        summary = merged
        for c, arms in summary["cells"].items():
            mtp, orth = arms.get("mtp3", {}), arms.get("orthrus", {})
            def metric(arm,key):
                return arm.get("metrics",{}).get(key,{}).get("avg")
            def tpot(arm):
                return metric(arm,"time_per_output_token")
            def accepted(arm):
                return (arm.get("acceptance") or {}).get("accepted_per_request_round")
            valid = all(arm.get("validation",{}).get("valid") for arm in (mtp,orth))
            checks = orth.get("runtime_checks",{})
            mtp_checks = mtp.get("runtime_checks",{})
            status = ("PASS" if valid else "INVALID") + " " + " ".join(
                f"{arm} {key}={fmt(metric(info,key))}" for arm,info in (("mtp3",mtp),("orthrus",orth))
                for key in ("error_request_count","cancelled_request_count","context_overflow_count"))
            if checks.get("nonfinite_fallbacks"):
                status += " nonfinite_fallbacks=" + str(checks["nonfinite_fallbacks"])
            if native:
                status += " " + " ".join(f"MTP3 {k}={v}" for k,v in mtp_checks.items())
            writer.writerow(("W16/full", "AgentX", c[1:],
                             *map(fmt,(metric(mtp,"output_token_throughput"), metric(orth,"output_token_throughput"),
                                      summary["orthrus_gain_pct"].get(c,{}).get("mtp3"),
                                      metric(mtp,"time_to_first_token"),metric(orth,"time_to_first_token"),tpot(mtp),tpot(orth),
                                      accepted(mtp),accepted(orth),(sum(mtp_checks[k] for k in ("errors","cancelled","target_replay_mismatches"))
                                      if native and all(k in mtp_checks for k in ("errors","cancelled","target_replay_mismatches"))
                                      else mtp.get("preemptions")),checks.get("capacity_fallbacks"),
                                      checks.get("decode_grant_stalls"))),status))
            # AgentX exports ITL even if the installed AIPerf has no explicit TPOT field.
            print(f"{c} AgentX mean ITL (ms): MTP3={fmt(metric(mtp,'inter_token_latency'))}, Orthrus={fmt(metric(orth,'inter_token_latency'))}",
                  file=sys.stderr)
        return
    if args.suite == "deepspec" and not native:
        for c in (16,32):
            path = args.previous_deep/f"deep/wide/w8/deepspec-full/c{c}"
            if not (path/"summary.csv").is_file():
                path = args.overnight/f"deep/wide/w8/deepspec-full/c{c}"
            render(path, "prior-dual-W8")
    if args.suite == "deepspec" and native:
        # Compare previously measured Dual-View Orthrus against the new native
        # baseline for its identical input cohort; never use its vLLM column.
        for c in (16, 32):
            current = args.root / f"deepspec/grouped-w16-c{c}/deepspec-full/c{c}"
            previous = args.previous_deep / f"deep/wide/w8/deepspec-full/c{c}"
            if not (previous / "summary.csv").is_file():
                previous = args.overnight / f"deep/wide/w8/deepspec-full/c{c}"
            identities = ("fixture.json", "head-conversion.json", "cpuset.txt")
            if not all((current / f).is_file() and (previous / f).is_file() and
                       (current / f).read_bytes() == (previous / f).read_bytes() for f in identities):
                continue
            baselines = {row["dataset"]: row for row in rows(current / "summary.csv")}
            for old in rows(previous / "summary.csv"):
                base = baselines.get(old["dataset"])
                if not base:
                    continue
                merged = {key: base.get(key) if key.startswith("mtp3_") else old.get(key) for key in fields}
                if (old.get("resource_status") == "PASS" and base.get("resource_status") == "PASS"
                        and float(base["mtp3_tok_s"]) > 0):
                    merged["orthrus_vs_mtp3_pct"] = (float(old["orthrus_tok_s"])/float(base["mtp3_tok_s"])-1)*100
                else:
                    merged["orthrus_vs_mtp3_pct"] = None
                writer.writerow(("historical-dual-W8",old["dataset"],c,*(fmt(merged.get(k)) for k in fields),
                                 "historical Orthrus / current native MTP3; " + old.get("resource_status","")))
    for phase in sorted((args.root/args.suite).glob("*")):
        for folder in sorted(phase.glob("*-full*/c*")):
            render(folder, phase.name)


if __name__ == "__main__":
    main()
