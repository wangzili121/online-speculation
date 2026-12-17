"""Collect admission and memory evidence for each paired core measurement."""

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

from core_profile import required_tokens
import native_mtp
from prepare import write_json


def hbm_snapshot(text, cards):
    # Keep only this TP group's card totals. Chip number is not physical NPU ID.
    result = {}
    current = None
    for line in text.splitlines():
        if "HBM-Usage(MB)" in line:
            current = None
        match = re.match(r"\|\s*(\d+)\s+\S+\s*\|", line)
        if match:
            current = match[1]
        if current in cards and re.search(r"[0-9a-fA-F]+:[0-9a-fA-F]+:\w+\.\d", line):
            pair = re.search(r"(\d+)\s*/\s*(\d+)\s*\|\s*$", line)
            if pair:
                result[current] = dict(used_mb=int(pair[1]), total_mb=int(pair[2]))
            current = None
    return result


def vllm_config(text):
    lines = re.findall(r"^vllm:cache_config_info\{([^\n]+)\}", text, re.M)
    if len(lines) != 1:
        return {}
    fields = dict(re.findall(r'(\w+)="([^"]*)"', lines[0]))
    data = {}
    for name in ("block_size", "effective_attention_block_size", "kv_cache_size_tokens",
                 "num_gpu_blocks", "mamba_block_size"):
        if fields.get(name, "").isdigit():
            data[name] = int(fields[name])
    for name in ("enable_prefix_caching", "gpu_memory_utilization"):
        data[name] = fields.get(name)
    return data


def native_mtp_capacity(payload):
    cache = payload["tp4"]["cache"]
    return dict(admission_budget_pages=int(cache["admission_budget_pages"]),
                pool_pages=int(cache["free_blocks"] + cache["used_blocks"] + 1),
                peak_used_pages=cache.get("peak_used_pages"),
                peak_admitted_pages=cache.get("peak_admitted_pages"))


def capture_metrics(arm, response, stats, evidence):
    if arm == "mtp3":
        if native_mtp.enabled():
            evidence.update(native_mtp_capacity(response.json()))
        else:
            evidence.update(vllm_config(response.text))
    else:
        tp = response.json()["tp4"]
        cache = tp.get("cache", {})
        for key in ("admission_budget_pages", "admission_watermark_pages", "peak_used_pages",
                    "peak_admitted_pages"):
            if key in cache:
                evidence[key] = cache[key]
        if "decode_grant_stalls" in cache:
            stats["decode_grant_stalls"] = int(cache["decode_grant_stalls"])


async def monitor(client, arm, evidence):
    """One independent metrics connection, never occupy a completion slot."""
    import httpx

    while True:
        await asyncio.sleep(2)
        try:
            res = await client.get("/metrics", timeout=1.5)
            res.raise_for_status()
            if arm == "mtp3" and not native_mtp.enabled():
                def gauge(name):
                    values = re.findall(rf"^vllm:{name}(?:\{{[^\n]*\}})?\s+(\S+)", res.text, re.M)
                    if not values:
                        raise ValueError(name)
                    return sum(int(float(v)) for v in values)
                active = gauge("num_requests_running")
                queued = gauge("num_requests_waiting")
            else:
                counts = res.json()["scheduler"]
                active, queued = counts["active"], counts["queued"]
            evidence["samples"] = evidence.get("samples", 0) + 1
            for name, value in (("running", active), ("waiting", queued)):
                evidence[name] = max(evidence.get(name, 0), value)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            evidence["sample_errors"] = evidence.get("sample_errors", 0) + 1


def audit(row, base, orthrus, rows):
    a, b = base["resources"], orthrus["resources"]
    cfg = orthrus["health"]["config"]
    n = row["concurrency"]
    output = base["provenance"]["max_tokens"]
    issues = []
    if len(rows) < n:
        issues.append("样本不足")
    for prefix, result in (("mtp3", base), ("orthrus", orthrus)):
        info = result["resources"]
        if result["summary"]["client_peak_in_flight"] != min(n, len(rows)):
            issues.append(prefix + " 客户端并发不足")
        for key in ("running", "waiting", "samples", "sample_errors"):
            row[f"{prefix}_sampled_{key}"] = info.get(key)
        cards = result["provenance"]["cards"].split(",")
        snapshot = info.get("ready_hbm_mb", {})
        if set(snapshot) != set(cards):
            issues.append(prefix + " 缺显存快照")
        else:
            row[f"{prefix}_ready_max_card_hbm_mb"] = max(v["used_mb"] for v in snapshot.values())
        if info.get("samples", 0) >= 3 and info.get("running", 0) < n and info.get("waiting", 0):
            issues.append(prefix + " 采样见排队且未见满并发")
    checks = [("orthrus_capacity_fallbacks", "Orthrus 容量回退"),
              ("orthrus_decode_grant_stalls", "Orthrus 等待 KV")]
    if native_mtp.enabled():
        checks.extend((("mtp3_errors", "MTP3 请求错误"), ("mtp3_cancelled", "MTP3 请求取消"),
                       ("mtp3_target_replay_mismatches", "MTP3 target replay mismatch")))
        mtp_cfg = base.get("health", {}).get("config", {})
        if (mtp_cfg.get("prefix_cache") is not False or mtp_cfg.get("mtp_draft_count") != 3
                or mtp_cfg.get("kv_admission_budget_tokens") != cfg.get("kv_admission_budget_tokens")):
            issues.append("原生 MTP3 配置未核实")
        row["mtp3_pool_pages"] = a.get("pool_pages")
        row["mtp3_available_tokens"] = min(a.get("pool_pages", 1)-1, a.get("admission_budget_pages",0)) * 128
        if row["mtp3_available_tokens"] < required_tokens(rows,n,output,128):
            issues.append("原生 MTP3 准入容量不足")
    else:
        if a.get("enable_prefix_caching") != "False" or a.get("gpu_memory_utilization") != "0.85":
            issues.append("vLLM 缓存配置未核实")
        checks.append(("mtp3_preemptions", "MTP3 抢占"))
    for key, label in checks:
        if row.get(key) is None:
            issues.append(label + "未采集")
        elif row[key]:
            issues.append(label)
    if any(result["resources"].get("sample_errors") for result in (base, orthrus)):
        issues.append("并发采样异常")
    page = a.get("effective_attention_block_size")
    available = a.get("kv_cache_size_tokens")
    row.update(vllm_requested_block=128, vllm_attention_block=page, vllm_kv_tokens=available,
               vllm_utilization=a.get("gpu_memory_utilization"), vllm_mamba_block=a.get("mamba_block_size"),
               pypto_page=cfg["kv_page_tokens"], pypto_attention_bytes_rank=b.get("kv_bytes_per_rank"),
               pypto_process_peak_used_pages=b.get("peak_used_pages"))
    if native_mtp.enabled():
        pass
    elif not page or not available:
        issues.append("vLLM 实际分页或容量未知")
    else:
        # Hybrid cache capacity is an estimate. Admission also depends on GDN state.
        row["vllm_attention_demand_est"] = required_tokens(rows, n, output, page)
        if row["vllm_attention_demand_est"] > available:
            issues.append("vLLM 估算容量不足")
    row["pypto_required_tokens"] = required_tokens(rows, n, output, cfg["kv_page_tokens"])
    if not b.get("pool_pages") or not b.get("admission_budget_pages") or "admission_watermark_pages" not in b:
        issues.append("Orthrus 实际容量未知")
    else:
        pages = min(b["pool_pages"] - 1 - b["admission_watermark_pages"], b["admission_budget_pages"])
        row["pypto_available_tokens"] = pages * cfg["kv_page_tokens"]
        if row["pypto_available_tokens"] < row["pypto_required_tokens"]:
            issues.append("Orthrus 准入容量不足")
    row["resource_status"] = "REVIEW" if issues else "PASS"
    row["resource_notes"] = "、".join(issues)


def plan_status(root):
    cells = json.loads((root / "kv-plan.json").read_bytes())
    count = sum(c["status"] == "READY" for c in cells.values())
    status = "SKIPPED_KV" if not count else "PARTIAL" if count < len(cells) else "READY"
    (root / "resource-status.txt").write_text(status + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "ready", "end"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--arm")
    parser.add_argument("--cards")
    args = parser.parse_args()
    if args.action == "plan":
        plan_status(args.root)
    else:
        snapshot = hbm_snapshot(sys.stdin.read(), args.cards.split(","))
        write_json(args.root / f"{args.arm}-hbm-{args.action}.json",
                   dict(timestamp=time.time(), cards=snapshot))
