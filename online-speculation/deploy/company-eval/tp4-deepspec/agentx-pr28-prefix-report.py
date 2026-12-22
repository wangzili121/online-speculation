"""Compare official C32 Orthrus configurations with the original PR28 MTP3."""
import csv
import json
import sys
from pathlib import Path


def load(root):
    return json.loads((root / "formal-c32/summary.json").read_text())


def decode_stalls(root, arm, result):
    stored = result.get("runtime_checks", {}).get("decode_grant_stalls")
    if stored is not None:
        return stored
    cell = root / "formal-c32" / arm / "c32"
    try:
        before, after = (json.loads((cell / f"metrics-{boundary}.txt").read_text())["tp4"]["cache"]["decode_grant_stalls"]
                         for boundary in ("before", "after"))
        return after - before
    except (OSError, KeyError, TypeError, ValueError):
        return None


def report(old32, old8, c886, current, reserve_reference=None):
    earlier, limited, prefix_fix, latest = map(load, (old32, old8, c886, current))
    previous = [earlier, limited, prefix_fix]
    previous_roots = [old32, old8, c886]
    if reserve_reference:
        previous.append(load(reserve_reference))
        previous_roots.append(reserve_reference)
    baseline = latest["cells"]["c32"]["mtp3"]
    for data in previous:
        if data["cells"]["c32"]["mtp3"] != baseline:
            raise ValueError("All summaries must reuse the same official MTP3 result")

    def rate(result):
        return result["metrics"]["output_token_throughput"]["avg"]

    old_rate = rate(earlier["cells"]["c32"]["orthrus"])
    eight_rate = rate(limited["cells"]["c32"]["orthrus"])
    prefix_rate = rate(prefix_fix["cells"]["c32"]["orthrus"])
    reserve_rate = rate(previous[-1]["cells"]["c32"]["orthrus"]) if reserve_reference else None
    base_rate = rate(baseline)
    extra_columns = ("vs_3746780_pct",) if reserve_reference else ()
    columns = ("version", "server_slots", "tok/s", "vs_MTP3_pct", "vs_de2_32_pct", "vs_de2_8_pct", "vs_c886_pct", *extra_columns, "TTFT_p50_ms",
               "TTFT_p95_ms", "TPOT_p50_ms", "TPOT_p95_ms", "accepted/round", "prefix_hit_pct",
               "active_mean", "active_peak", "decode_grant_stalls", "HBM_GiB", "completed", "submission_valid")

    def fmt(value):
        return f"{value:.2f}" if isinstance(value, float) else (
            "—" if value is None else value)

    rows = []
    arms = [(current, latest, "mtp3")]
    arms.extend((root, data, "orthrus") for root, data in zip(previous_roots, previous))
    arms.append((current, latest, "orthrus"))
    for root, data, arm in arms:
        deployment = data["deployments"][arm]
        result = data["cells"]["c32"][arm]
        validation = result["validation"]
        if not validation.get("valid") or validation.get("submission_valid") is not True:
            raise ValueError("Only valid formal C32 results can be compared")
        metrics = result["metrics"]
        runtime = result.get("runtime_samples", {})
        acceptance = result.get("acceptance") or {}

        def get(metric, key="avg"):
            return metrics.get(metric, {}).get(key)

        throughput = rate(result)
        extra_values = [100 * (throughput / reserve_rate - 1) if arm == "orthrus" else None] if reserve_reference else []
        rows.append([deployment["software"].split("/")[0][:7] + " " + arm,
                     deployment["max_active"], throughput, 100 * (throughput / base_rate - 1),
                     100 * (throughput / old_rate - 1) if arm == "orthrus" else None,
                     100 * (throughput / eight_rate - 1) if arm == "orthrus" else None,
                     100 * (throughput / prefix_rate - 1) if arm == "orthrus" else None,
                     *extra_values,
                     get("time_to_first_token", "p50"), get("time_to_first_token", "p95"),
                     get("time_per_output_token", "p50"), get("time_per_output_token", "p95"),
                     acceptance.get("accepted_per_request_round"), get("overall_usage_prompt_cache_read_pct"),
                     runtime.get("active_mean"), runtime.get("active_peak"), decode_stalls(root, arm, result), validation.get("peak_hbm_gib"),
                     validation.get("completed"), validation["submission_valid"]])

    target = current / "prefix-comparison.tsv"
    pending = target.with_suffix(".tmp")
    with pending.open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        writer.writerows([fmt(value) for value in row] for row in rows)
    pending.replace(target)
    print(target)


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
