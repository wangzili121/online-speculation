"""Summarize independent four-arm dataset runs after all arms complete."""
import argparse
import csv
import json
from pathlib import Path

ARMS = (
    ("AR", "ar_stream"),
    ("离线头冻结", "fixed_stream"),
    ("全程在线", "online_stream"),
    ("更新后冻结（同流回放）", "frozen_seen_stream"),
)


def summarize(folder, domains):
    rows, holdouts = [], []
    fingerprint = None
    for domain in domains:
        report = json.loads((folder / domain / "report.json").read_text())
        if not report["complete"] or report["config"]["domain"] != domain:
            raise ValueError(f"Incomplete or mislabelled result for {domain}")
        identity = {key: report[key] for key in ("tp", "model_hashes", "head_hashes", "image_id", "source_pins", "physical_devices")}
        identity["config"] = {k: v for k, v in report["config"].items() if k not in ("domain", "output")}
        if fingerprint is not None and fingerprint != identity:
            raise ValueError(f"Different initial weights, resource assignment or settings on {domain}")
        fingerprint = identity
        p = report["phases"]
        online = p["online_stream"]
        if online["end_version"] <= online["start_version"]:
            raise ValueError(f"No publication on {domain}")
        expected = [[r["id"] for r in batch["requests"]] for batch in p["ar_stream"]["batches"]]
        for _, key in ARMS:
            actual = [[r["id"] for r in batch["requests"]] for batch in p[key]["batches"]]
            if actual != expected or p[key].get("greedy_mismatches"):
                raise ValueError(f"Unpaired workloads on {domain}/{key}")
        ar = p["ar_stream"]["total"]["output_tok_s"]
        fixed = p["fixed_stream"]["total"]["output_tok_s"]
        for label, key in ARMS:
            m = p[key]["total"]
            speed = m["output_tok_s"]
            rows.append(dict(dataset=domain, arm=label, tok_s=speed, vs_ar_pct=(speed/ar-1)*100,
                             vs_fixed_pct=(speed/fixed-1)*100, requests=m["requests"],
                             output_tokens=m["output_tokens"], seconds=m["seconds"],
                             accepted_per_round=m["accepted_per_draft_round"], acceptance=m["candidate_acceptance"],
                             ttft_p95_ms=m["ttft_p95_ms"], tpot_p95_ms=m["tpot_p95_ms"],
                             updates=len(report["updates"]) if key == "online_stream" else 0,
                             head_version=p[key]["end_version"]))
        a, f, o = [p[key]["total"] for key in ("ar_holdout", "fixed_holdout", "frozen_holdout")]
        holdouts.append((domain, a, f, o))

    with (folder / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Orthrus 数据集对照", "",
        "每个数据集同卡、同 TP2、同一请求顺序。持续在线含反馈、优化器和权重发布。",
        "回放组使用最后实际发布的头，对已参与更新的请求重跑，独立留出单列。", "",
        "| 数据集 | 请求 | AR | 离线头冻结 | 全程在线 | 更新后冻结（同流回放） | 在线 vs AR | 在线 vs 初始固定 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for j in range(0, len(rows), len(ARMS)):
        ar, fixed, online, frozen = rows[j:j+len(ARMS)]
        lines.append(f"| {ar['dataset']} | {ar['requests']} | {ar['tok_s']:.2f} | {fixed['tok_s']:.2f} "
                     f"| {online['tok_s']:.2f} | {frozen['tok_s']:.2f} | {online['vs_ar_pct']:+.2f}% | {online['vs_fixed_pct']:+.2f}% |")
    lines += ["", "吞吐单位为 output tok/s。每组实际的输出 token 数、接受率和 p95 延迟见 results.csv。", "",
              "## 独立留出请求", "",
              "| 数据集 | 请求 | AR | 离线头冻结 | 更新后冻结 | 更新后 vs 离线头 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, a, f, o in holdouts:
        ar, initial, updated = (m["output_tok_s"] for m in (a, f, o))
        lines.append(f"| {name} | {a['requests']} | {ar:.2f} | {initial:.2f} | {updated:.2f} | {(updated/initial-1)*100:+.2f}% |")
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("domains", nargs="+")
    args = parser.parse_args()
    summarize(args.folder, args.domains)
