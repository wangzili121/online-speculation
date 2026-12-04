"""Write paired, per-dataset inference results for the pinned DeepSpec prompts."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

from prepare_data import DEEPSPEC_HASHES, DEEPSPEC_REV


def summarize(root):
    report = json.loads((root / "report.json").read_text())
    config = report["config"]
    if (not report["complete"] or report.get("deepspec_revision") != DEEPSPEC_REV
            or not config["mtp"] or config["layers"] or config["temperature"]
            or config["concurrency"] != 1 or (config["width"], config["candidates"]) != (8, 7)
            or report["arm_settings"]["fixed"]["verify_rows"] != 8):
        raise ValueError("Expected a complete, paired DeepSpec K8 inference report")

    pins = report["source_pins"]
    native_pin = pins.get("native", pins["qwen"])
    arms = (("ar", "AR"), ("mtp", "MTP3"), ("fixed", "Orthrus K8"))
    phases = report["phases"]
    by_arm = {}
    for arm, _ in arms:
        by_domain = defaultdict(list)
        for batch in phases[f"{arm}_stream"]["batches"]:
            by_domain[batch["domain"]].extend(batch["requests"])
        by_arm[arm] = by_domain

    rows = []
    for name, expected_hash in DEEPSPEC_HASHES.items():
        if report["dataset_hashes"][f"deepspec-{name}.jsonl"] != expected_hash:
            raise ValueError(f"Unexpected {name} prompt revision")
        ar = phases["ar_stream"]["by_domain"][name]["output_tok_s"]
        mtp = phases["mtp_stream"]["by_domain"][name]["output_tok_s"]
        reference = by_arm["ar"][name]
        request_ids = [request["id"] for request in reference]
        if len(request_ids) != config["stream"] or len(set(request_ids)) != len(request_ids):
            raise ValueError(f"Incomplete {name}/ar request coverage")
        mismatches = {}
        for arm, _ in arms:
            requests = by_arm[arm][name]
            if [request["id"] for request in requests] != request_ids:
                raise ValueError(f"Unpaired request coverage for {name}/{arm}")
            mismatches[arm] = sum(a["tokens"] != b["tokens"] for a, b in zip(reference, requests, strict=True))

        for arm, label in arms:
            m = phases[f"{arm}_stream"]["by_domain"][name]
            c = m["counters"]
            rounds = c["decode_rounds"]
            requests = by_arm[arm][name]
            lengths = [len(request["tokens"]) for request in requests]
            if m["requests"] != len(requests) or m["output_tokens"] != sum(lengths):
                raise ValueError(f"Inconsistent request totals for {name}/{arm}")
            # Prefill produces the first output before any decode round. Using
            # emitted tokens also accounts for EOS and the final budget limit.
            decode_tokens = sum(max(0, length - 1) for length in lengths)
            committed_per_round = decode_tokens / rounds if rounds else None
            speed = m["output_tok_s"]
            rows.append(dict(
                dataset=name, arm=label, serving_sha=pins["qwen"] if arm == "fixed" else native_pin,
                requests=len(requests), output_tokens=m["output_tokens"],
                output_tokens_p50=median(lengths),
                output_cap_hits=sum(request["finish_reason"] == "length" for request in requests),
                tok_s=speed, vs_ar_pct=None if mismatches[arm] else 100 * (speed / ar - 1),
                vs_mtp_pct=None if mismatches[arm] or mismatches["mtp"] else 100 * (speed / mtp - 1),
                decode_rounds=rounds, decode_output_tokens=decode_tokens, accepted=c["accepted"], proposed=c["proposed"],
                accepted_candidates_per_round=m["accepted_per_draft_round"], acceptance=m["candidate_acceptance"],
                accepted_length_including_bonus=committed_per_round if arm != "ar" else None,
                decode_output_tok_s=decode_tokens / (c["decode_round_ns"] / 1e9) if c["decode_round_ns"] else None,
                draft_ms_per_decode_round=c["decode_draft_ns"] / rounds / 1e6 if c["decode_draft_ns"] else None,
                target_ms_per_decode_round=c["decode_target_ns"] / rounds / 1e6 if rounds else None,
                decode_ms_per_round=c["decode_round_ns"] / rounds / 1e6 if rounds else None,
                flow_ms_per_decode_round=m["seconds"] * 1000 / rounds if rounds else None,
                verify_calls_per_draft_round=m.get("verify_calls_per_draft_round"), greedy_mismatches=mismatches[arm],
                ttft_p95_ms=m["ttft_p95_ms"], tpot_p95_ms=m["tpot_p95_ms"]))

    with (root / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    def fmt(value):
        return "—" if value is None else f"{value:.2f}"

    input_cap = config.get("max_input_tokens") or (config["context"] - config["max_tokens"])
    lines = [
        "# Qwen3.8-27B · DeepSpec prompts",
        "",
        f"AR/MTP3 `{native_pin}` · Orthrus `{pins['qwen']}` · TP{report['tp']} · cards {report['physical_devices']}.",
        f"Context {config['context']} · input cap {input_cap} · output cap {config['max_tokens']} "
        f"· concurrency {config['concurrency']} · greedy.",
        "End-to-end throughput includes prefill. Decode throughput uses runner wall time after the first token.",
        "Committed tokens per decode round include target tokens actually emitted, excluding the first prefill token.",
        "MTP3 target time includes fused drafting. Stage timing and acceptance counters are in results.csv.",
        "",
        "| Dataset | Arm | E2E tok/s | vs AR % | vs MTP3 % | Decode tok/s | Committed/round | Draft accepted/round | Output tokens p50 | Cap hits | AR mismatches |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(f"| {row['dataset']} | {row['arm']} | {fmt(row['tok_s'])} | "
                     f"{fmt(row['vs_ar_pct'])} | {fmt(row['vs_mtp_pct'])} | {fmt(row['decode_output_tok_s'])} | "
                     f"{fmt(row['accepted_length_including_bonus'])} | {fmt(row['accepted_candidates_per_round'])} | "
                     f"{fmt(row['output_tokens_p50'])} | {row['output_cap_hits']}/{row['requests']} | "
                     f"{row['greedy_mismatches']} |")
    if any(row["greedy_mismatches"] for row in rows):
        lines += ["", "Speedups are omitted for pairs with divergent greedy outputs."]
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
