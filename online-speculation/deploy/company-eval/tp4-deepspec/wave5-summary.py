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
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("mode", "dataset", "C", "MTP3_tok/s", "Orthrus_tok/s", "vs_MTP3_pct",
                     "MTP3_TTFT_ms", "Orthrus_TTFT_ms", "MTP3_TPOT_ms", "Orthrus_TPOT_ms",
                     "MTP3_accept", "Orthrus_accept", "MTP3_preemptions", "Orthrus_capacity_fallback",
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
            writer.writerow((label, row["dataset"], row["concurrency"], *(fmt(row.get(k)) for k in fields), status))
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
        summary = json.loads((args.root/"agentx"/"summary.json").read_bytes())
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
            status = ("PASS" if valid else "INVALID") + " " + " ".join(
                f"{arm} {key}={fmt(metric(info,key))}" for arm,info in (("mtp3",mtp),("orthrus",orth))
                for key in ("error_request_count","cancelled_request_count","context_overflow_count"))
            if checks.get("nonfinite_fallbacks"):
                status += " nonfinite_fallbacks=" + str(checks["nonfinite_fallbacks"])
            writer.writerow(("W16/full", "AgentX", c[1:],
                             *map(fmt,(metric(mtp,"output_token_throughput"), metric(orth,"output_token_throughput"),
                                      summary["orthrus_gain_pct"].get(c,{}).get("mtp3"),
                                      metric(mtp,"time_to_first_token"),metric(orth,"time_to_first_token"),tpot(mtp),tpot(orth),
                                      accepted(mtp),accepted(orth),mtp.get("preemptions"),checks.get("capacity_fallbacks"),
                                      checks.get("decode_grant_stalls"))),status))
            # AgentX exports ITL even if the installed AIPerf has no explicit TPOT field.
            print(f"{c} AgentX mean ITL (ms): MTP3={fmt(metric(mtp,'inter_token_latency'))}, Orthrus={fmt(metric(orth,'inter_token_latency'))}",
                  file=sys.stderr)
        return
    if args.suite == "deepspec":
        for width in (16,8):
            path = args.previous_deep/f"deep/main/w{width}/deepspec-full/c1-4-8"
            if (path/"summary.csv").is_file():
                render(path, f"dc38dd7-W{width}-reused")
        for c in (16,32):
            path = args.previous_deep/f"deep/wide/w8/deepspec-full/c{c}"
            if not (path/"summary.csv").is_file():
                path = args.overnight/f"deep/wide/w8/deepspec-full/c{c}"
            render(path, "prior-dual-W8")
    for phase in sorted((args.root/args.suite).glob("*")):
        for folder in sorted(phase.glob("*-full*/c*")):
            render(folder, phase.name)


if __name__ == "__main__":
    main()
