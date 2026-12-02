"""Summarize paired dataset runs after all arms complete."""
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


def summarize(folder, domains, require_mtp=False):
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
        mtp = p.get("mtp_stream")
        if require_mtp and mtp is None:
            raise ValueError(f"No MTP3 result for {domain}; use a fresh RUN_DIR")
        arms = (ARMS[0], ("原生 MTP3", "mtp_stream"), *ARMS[1:]) if mtp else ARMS
        expected = [[r["id"] for r in batch["requests"]] for batch in p["ar_stream"]["batches"]]
        for _, key in arms:
            actual = [[r["id"] for r in batch["requests"]] for batch in p[key]["batches"]]
            if actual != expected or (key != "mtp_stream" and p[key].get("greedy_mismatches")):
                raise ValueError(f"Unpaired workloads on {domain}/{key}")
        ar = p["ar_stream"]["total"]["output_tok_s"]
        fixed = p["fixed_stream"]["total"]["output_tok_s"]
        mtp_speed = mtp["total"]["output_tok_s"] if mtp else None
        for label, key in arms:
            m = p[key]["total"]
            speed = m["output_tok_s"]
            rows.append(dict(dataset=domain, arm=label, tok_s=speed, vs_ar_pct=(speed/ar-1)*100,
                             vs_mtp_pct=(speed/mtp_speed-1)*100 if mtp_speed is not None else None,
                             vs_fixed_pct=(speed/fixed-1)*100, requests=m["requests"],
                             output_tokens=m["output_tokens"], seconds=m["seconds"],
                             accepted_per_round=m["accepted_per_draft_round"], acceptance=m["candidate_acceptance"],
                             verify_calls_per_draft_round=m.get("verify_calls_per_draft_round"),
                             verify_ms_per_draft_round=m.get("verify_ms_per_draft_round"),
                             ttft_p95_ms=m["ttft_p95_ms"], tpot_p95_ms=m["tpot_p95_ms"],
                             updates=m["counters"].get("updates", len(report["updates"])) if key == "online_stream" else 0,
                             greedy_mismatches=len(p[key]["greedy_mismatches"]) if "greedy_mismatches" in p[key]
                             else (0 if key == "ar_stream" and not report["config"]["temperature"] else None),
                             baseline_reused=key.removesuffix("_stream") in report.get("reused_baseline", {}).get("arms", ()),
                             head_version=p[key]["end_version"]))
        a, f, o = [p[key]["total"] for key in ("ar_holdout", "fixed_holdout", "frozen_holdout")]
        mtp_holdout = p["mtp_holdout"] if mtp else None
        holdouts.append((domain, a, f, o, mtp_holdout))

    with (folder / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    def percent(value):
        return "—" if value is None else f"{value:+.2f}%"

    lines = [
        "# Orthrus 数据集对照", "",
        "每个数据集同卡、同 TP2、同一请求顺序。持续在线含反馈、优化器和权重发布。",
        "回放组用最后实际发布的头重跑在线流。下方另列独立留出请求的结果。", "",
        "| 数据集 | 模式 | 请求 | output tok/s | 相对 AR | 相对 MTP3 | 相对固定起草 | 与 AR 分叉请求 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        mismatches = row["greedy_mismatches"]
        lines.append(f"| {row['dataset']} | {row['arm']} | {row['requests']} | {row['tok_s']:.2f} "
                     f"| {percent(row['vs_ar_pct'])} | {percent(row['vs_mtp_pct'])} "
                     f"| {percent(row['vs_fixed_pct'])} | {'—' if mismatches is None else mismatches} |")
    if any(row["greedy_mismatches"] for row in rows):
        lines += ["", "存在 greedy 输出分叉。涉及分叉组的吞吐差异需结合实际输出核查。"]
    lines += ["", "接受率、每轮验证调用与耗时、p95 延迟和更新次数见 results.csv。", "",
              "## 独立留出请求", "",
              "| 数据集 | 请求 | AR | MTP3 | 离线头冻结 | 更新后冻结 | 更新后 vs AR | 更新后 vs MTP3 | MTP3 与 AR 分叉请求 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, a, f, o, mtp in holdouts:
        ar, initial, updated = (m["output_tok_s"] for m in (a, f, o))
        mtp_speed = mtp["total"]["output_tok_s"] if mtp else None
        mtp_text = "—" if mtp_speed is None else f"{mtp_speed:.2f}"
        mtp_gain = percent((updated/mtp_speed-1)*100 if mtp_speed is not None else None)
        mismatches = len(mtp["greedy_mismatches"]) if mtp else "—"
        lines.append(f"| {name} | {a['requests']} | {ar:.2f} | {mtp_text} | {initial:.2f} | {updated:.2f} "
                     f"| {percent((updated/ar-1)*100)} | {mtp_gain} | {mismatches} |")
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("domains", nargs="+")
    parser.add_argument("--require-mtp", action="store_true")
    args = parser.parse_args()
    summarize(args.folder, args.domains, args.require_mtp)
