"""Summarize paired dataset runs after all arms complete."""
import argparse
from collections import Counter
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
        config = report["config"]
        deepspec = config.get("deepspec_online", False)
        labelled = (config["domain"] == "dspark" and config["deepspec_datasets"] == [domain]
                    if deepspec else config["domain"] == domain)
        if not report["complete"] or not labelled:
            raise ValueError(f"Incomplete or mislabelled result for {domain}")
        identity = {key: report[key] for key in ("tp", "model_hashes", "head_hashes", "image_id", "source_pins", "physical_devices")}
        if deepspec:
            identity["online_context_patch"] = report.get("online_context_patch")
        identity["config"] = {k: v for k, v in config.items()
                              if k not in ("domain", "output", "deepspec_datasets")}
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
        if config.get("update_limit") is not None:
            arms = tuple(("在线（按步数预算）" if key == "online_stream" else label, key) for label, key in arms)
        if deepspec and "frozen_seen_stream" not in p:
            arms = arms[:-1]
        expected = [[r["id"] for r in batch["requests"]] for batch in p["ar_stream"]["batches"]]
        for _, key in arms:
            actual = [[r["id"] for r in batch["requests"]] for batch in p[key]["batches"]]
            if actual != expected or (not deepspec and key != "mtp_stream" and p[key].get("greedy_mismatches")):
                raise ValueError(f"Unpaired workloads on {domain}/{key}")
        ar = p["ar_stream"]["total"]["output_tok_s"]
        fixed = p["fixed_stream"]["total"]["output_tok_s"]
        mtp_speed = mtp["total"]["output_tok_s"] if mtp else None
        for label, key in arms:
            m = p[key]["total"]
            speed = m["output_tok_s"]
            stats = m["counters"]
            callback_s = stats.get("online_callback_ns", 0) / 1e9
            discounted_speed = (m["output_tokens"] / (m["seconds"] - callback_s)
                                if 0 < callback_s < m["seconds"] else None)
            rows.append(dict(dataset=domain, arm=label, tok_s=speed, vs_ar_pct=(speed/ar-1)*100,
                             vs_mtp_pct=(speed/mtp_speed-1)*100 if mtp_speed is not None else None,
                             vs_fixed_pct=(speed/fixed-1)*100, requests=m["requests"],
                             output_tokens=m["output_tokens"], seconds=m["seconds"],
                             accepted_per_round=m["accepted_per_draft_round"], acceptance=m["candidate_acceptance"],
                             verify_calls_per_draft_round=m.get("verify_calls_per_draft_round"),
                             verify_ms_per_draft_round=m.get("verify_ms_per_draft_round"),
                             ttft_p95_ms=m["ttft_p95_ms"], tpot_p95_ms=m["tpot_p95_ms"],
                             learner_callbacks_s=callback_s if key == "online_stream" and deepspec else None,
                             online_excluding_callbacks_tok_s=discounted_speed,
                             updates=m["counters"].get("updates", len(report["updates"])) if key == "online_stream" else 0,
                             publications=stats.get("publications", 0),
                             greedy_mismatches=len(p[key]["greedy_mismatches"]) if "greedy_mismatches" in p[key]
                             else (0 if key == "ar_stream" and not report["config"]["temperature"] else None),
                             baseline_reused=key.removesuffix("_stream") in report.get("reused_baseline", {}).get("arms", ()),
                             head_version=p[key]["end_version"]))
        a, f, o = [p[key]["total"] for key in ("ar_holdout", "fixed_holdout", "frozen_holdout")]
        mtp_holdout = p["mtp_holdout"] if mtp else None
        expected_holdout = [[r["id"] for r in batch["requests"]] for batch in p["ar_holdout"]["batches"]]
        holdout_arms = ("fixed_holdout", "frozen_holdout") + (("mtp_holdout",) if mtp else ())
        for key in holdout_arms:
            if [[r["id"] for r in batch["requests"]] for batch in p[key]["batches"]] != expected_holdout:
                raise ValueError(f"Unpaired holdout workloads on {domain}/{key}")
        holdouts.append((domain, a, f, o, mtp_holdout, len(p["frozen_holdout"].get("greedy_mismatches", ()))))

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
    if deepspec:
        if config.get("update_limit") is not None:
            lines[2] = f"各组使用同卡、同 TP2、同一请求顺序。在线组最多更新 {config['update_limit']} 步，吞吐计入更新和发布。"
        lines[3] = "留出请求未参与在线更新。冻结组在独立的纯推理 worker 上加载最后发布的 head。"
        lines.extend(["", "## 在线更新计时", "",
                      "折算吞吐按同一在线流的墙钟时间扣除实测同步 learner 回调时间计算。", "",
                      "| 数据集 | 在线 tok/s | learner 回调秒数 | 扣除回调后 tok/s | 更新 / 发布 |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for row in (item for item in rows if item["learner_callbacks_s"] is not None):
            estimate = row["online_excluding_callbacks_tok_s"]
            estimate_text = "—" if estimate is None else f"{estimate:.2f}"
            lines.append(f"| {row['dataset']} | {row['tok_s']:.2f} | {row['learner_callbacks_s']:.2f} "
                         f"| {estimate_text} | {row['updates']} / {row['publications']} |")
    lines += ["", "接受率、每轮验证调用与耗时、p95 延迟和更新次数见 results.csv。", "",
              "## 独立留出请求", "",
              "| 数据集 | 请求 | AR | MTP3 | 离线头冻结 | 更新后冻结 | 更新后 vs 离线头 | 更新后 vs AR | 更新后 vs MTP3 | 每轮接受（离线头 → 更新后） | MTP3 与 AR 分叉请求 | 冻结头与 AR 分叉请求 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, a, f, o, mtp, frozen_mismatches in holdouts:
        ar, initial, updated = (m["output_tok_s"] for m in (a, f, o))
        mtp_speed = mtp["total"]["output_tok_s"] if mtp else None
        mtp_text = "—" if mtp_speed is None else f"{mtp_speed:.2f}"
        mtp_gain = percent((updated/mtp_speed-1)*100 if mtp_speed is not None else None)
        mismatches = len(mtp["greedy_mismatches"]) if mtp else "—"
        accepted = [m.get("accepted_per_draft_round") for m in (f, o)]
        accepted_text = " → ".join("—" if value is None else f"{value:.2f}" for value in accepted)
        lines.append(f"| {name} | {a['requests']} | {ar:.2f} | {mtp_text} | {initial:.2f} | {updated:.2f} "
                     f"| {percent((updated/initial-1)*100)} | {percent((updated/ar-1)*100)} | {mtp_gain} "
                     f"| {accepted_text} | {mismatches} | {frozen_mismatches} |")
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_arena_pair(folder):
    name = "arena-hard-v2"
    reference = None
    lines = ["# Arena-Hard-v2 英语写作在线对照", "",
             "两组使用同一批写作留出题。在线请求流的吞吐分别与该组自己的基线对比。", "",
             "| 更新请求流 | 写作 / 难题 | 实际更新 / 发布 | 教师位置 | 留出 AR tok/s | MTP3 tok/s | 初始头 tok/s | 更新后 tok/s | 冻结吞吐变化 | 每轮接受前后 | 留出 AR 分叉（初始 / 更新后） |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    budgets = []
    for cohort in ("writing", "mixed"):
        directory = folder / cohort / name
        report = json.loads((directory / "report.json").read_text())
        workload = json.loads((directory / "workload.json").read_text())
        if not report["complete"] or report["config"]["arena_cohort"] != cohort:
            raise ValueError(f"Missing a completed Arena cohort: {cohort}")
        identity = {key: report[key] for key in ("head_hashes", "model_hashes", "source_pins", "dataset_hashes",
                                                 "physical_devices", "host", "tp", "image_id", "online_context_patch")}
        identity["config"] = {key: value for key, value in report["config"].items() if key != "arena_cohort"}
        identity["holdout"] = workload["holdout"]
        identity["ar_outputs"] = [(row["id"], row["tokens"])
                                  for batch in report["phases"]["ar_holdout"]["batches"] for row in batch["requests"]]
        if reference is not None and identity != reference:
            raise ValueError("Arena cohorts have different initial conditions or holdout prompts")
        reference = identity
        groups = Counter(row["group"] for wave in workload["stream"] for row in wave)
        ar, mtp, fixed, frozen = (report["phases"][f"{arm}_holdout"] for arm in ("ar", "mtp", "fixed", "frozen"))
        speeds = [phase["total"]["output_tok_s"] for phase in (ar, mtp, fixed, frozen)]
        speed_text = " | ".join(f"{speed:.2f}" for speed in speeds)
        gain = speeds[-1] / speeds[-2] - 1
        accepted = [phase["total"]["accepted_per_draft_round"] for phase in (fixed, frozen)]
        accepted_text = " → ".join("—" if value is None else f"{value:.2f}" for value in accepted)
        mismatches = [len(phase["greedy_mismatches"]) for phase in (fixed, frozen)]
        counts = report["phases"]["online_stream"]["total"]["counters"]
        supervised = sum(record["supervised"] for record in report["updates"])
        budgets.append((counts["updates"], report["config"]["update_limit"]))
        lines.append(f"| {cohort} | {groups['creative_writing']} / {groups['hard_prompt']} "
                     f"| {counts['updates']} / {counts['publications']} | {supervised} | {speed_text} "
                     f"| {gain:+.2%} | {accepted_text} | {mismatches[0]} / {mismatches[1]} |")
    if any(actual != target for actual, target in budgets):
        lines.extend(["", "至少一组未跑满更新预算，比较时保留实际更新量差异。"])
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("domains", nargs="*")
    parser.add_argument("--require-mtp", action="store_true")
    parser.add_argument("--arena-pair", action="store_true")
    args = parser.parse_args()
    if args.arena_pair:
        summarize_arena_pair(args.folder)
    elif args.domains:
        summarize(args.folder, args.domains, args.require_mtp)
    else:
        parser.error("Supply dataset names or --arena-pair")
