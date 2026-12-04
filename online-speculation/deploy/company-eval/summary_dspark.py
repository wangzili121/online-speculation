"""Write paired, per-dataset inference results for the pinned DeepSpec prompts."""

import csv
import json
from pathlib import Path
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
    rows = []
    phases = report["phases"]
    for name, expected_hash in DEEPSPEC_HASHES.items():
        if report["dataset_hashes"][f"deepspec-{name}.jsonl"] != expected_hash:
            raise ValueError(f"Unexpected {name} prompt revision")
        ar = phases["ar_stream"]["by_domain"][name]["output_tok_s"]
        mtp = phases["mtp_stream"]["by_domain"][name]["output_tok_s"]
        for arm, label in (("ar", "AR"), ("mtp", "MTP3"), ("fixed", "Orthrus K8")):
            phase = phases[f"{arm}_stream"]
            m = phase["by_domain"][name]
            c = m["counters"]
            rounds = c["decode_rounds"]
            if rounds <= 0 or m["requests"] != config["stream"]:
                raise ValueError(f"Incomplete {name}/{arm} request coverage")
            mismatch = sum(id_.startswith(f"deepspec:{name}:") for id_ in phase.get("greedy_mismatches", []))
            speed = m["output_tok_s"]
            accepted = m["accepted_per_draft_round"]
            rows.append(dict(
                dataset=name, arm=label, serving_sha=pins["qwen"] if arm == "fixed" else native_pin,
                requests=m["requests"], output_tokens=m["output_tokens"],
                tok_s=speed, vs_ar_pct=100 * (speed / ar - 1), vs_mtp_pct=100 * (speed / mtp - 1),
                decode_rounds=rounds, accepted=c["accepted"], proposed=c["proposed"],
                accepted_candidates_per_round=accepted, acceptance=m["candidate_acceptance"],
                accepted_length_including_bonus=1 + accepted if accepted is not None else None,
                draft_ms_per_decode_round=c["decode_draft_ns"] / rounds / 1e6 if c["decode_draft_ns"] else None,
                target_ms_per_decode_round=c["decode_target_ns"] / rounds / 1e6,
                decode_ms_per_round=c["decode_round_ns"] / rounds / 1e6,
                flow_ms_per_decode_round=m["seconds"] * 1000 / rounds,
                verify_calls_per_draft_round=m.get("verify_calls_per_draft_round"), greedy_mismatches=mismatch,
                ttft_p95_ms=m["ttft_p95_ms"], tpot_p95_ms=m["tpot_p95_ms"]))

    with (root / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    def fmt(value):
        return "—" if value is None else f"{value:.2f}"

    lines = [
        "# Qwen3.8-27B · DeepSpec prompts",
        "",
        f"AR/MTP3 `{native_pin}` · Orthrus `{pins['qwen']}` · TP{report['tp']} · cards {report['physical_devices']}.",
        "Throughput uses the full request wall time. Decode timings exclude prefill and request scheduling.",
        "MTP3 target timing includes its fused shallow draft. Accepted counts exclude the target bonus token.",
        "",
        "| Dataset | Arm | tok/s | Accepted/round | Draft ms/round | Target ms/round | Decode ms/round | Full flow ms/round | AR mismatches |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(f"| {row['dataset']} | {row['arm']} | {fmt(row['tok_s'])} | "
                     f"{fmt(row['accepted_candidates_per_round'])} | {fmt(row['draft_ms_per_decode_round'])} | "
                     f"{fmt(row['target_ms_per_decode_round'])} | {fmt(row['decode_ms_per_round'])} | "
                     f"{fmt(row['flow_ms_per_decode_round'])} | {row['greedy_mismatches']} |")
    if any(row["greedy_mismatches"] for row in rows):
        lines += ["", "Compare throughput only between arms with identical greedy outputs."]
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
