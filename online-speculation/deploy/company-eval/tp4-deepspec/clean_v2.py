"""Contract for clean-v2. Only a private copy may receive the K32 loader adapter."""
import importlib
import os
import re

from newtpf_phase0 import require, read
from newtpf_plan import sha256

SCHEDULE_OVERRIDES = ("TP4_ORTHRUS_RESERVE_PREFILL", "TP4_ORTHRUS_DECODE_QUOTA_MIN",
                      "TP4_ORTHRUS_SCHEDULE_MODE")
PIN = "98752784548b777b2377a9084411c3716eb341d6"


def revision(value):
    if not re.fullmatch("[0-9a-f]{40}", value):
        raise ValueError("Expected a full 40-character serving commit")
    return value


def enabled():
    return os.getenv("CLEAN_V2") == "1"


def use_defaults(env):
    for key in SCHEDULE_OVERRIDES:
        env.pop(key, None)
    env.update(CLEAN_V2="1", TP4_ORTHRUS_PREWARM="1")


def prepare(source, head):
    require((source / "pypto.pin").read_text().strip() == PIN, "Runtime pin changed")
    root = source / "serving/orthrus"
    runner = (root / "batch/runner.py").read_text()
    require("TP4_ORTHRUS_PREWARM" in runner and "warmup(self)" in runner
            and (root / "batch/warmup.py").is_file(), "Missing startup graph warmup")
    api = (source / "serving/api.py").read_text()
    require(all(key in api for key in ("x-pypto-cache-namespace", "tool_choice", "stop_strings")),
            "Missing completions/chat API support")
    require(read(head / "manifest.json")["block_size"] == 32, "Expected K32 training head")
    files = [root / name for name in ("config.py", "checkpoint.py")]
    before = {p: sha256(p) for p in files}
    # Preserve native K32 loaders. The old patch's metrics and scheduler edits are unnecessary.
    if "block_size != BLOCK_WIDTH" in files[0].read_text():
        importlib.import_module("ultimate-compat").adapt_k32(source)
    return {str(p.relative_to(source)): dict(original=before[p], effective=sha256(p))
            for p in files if before[p] != sha256(p)}


def check_config(cfg):
    long = cfg["max_model_len"] == 262144
    orth = cfg["orthrus"]
    expected = dict(block_size=16, verify_max_candidates=15, dynamic_block=True,
                    dynamic_widths=[4, 8, 16], entropy_wave_packing=True,
                    compact_heap=long, sharded_embedding=long, host_prefix_mirror=False,
                    draft_window_tokens=8192 if long else 0,
                    draft_window_policy="mean" if long else "tail")
    require("dual_view" not in orth and all(orth.get(k) == v for k, v in expected.items()),
            "Unexpected clean-v2 Orthrus config")
    quota = orth["decode_quota_min"]
    require(type(quota) in (int, float) and 0 <= quota <= 1
            and orth["schedule_mode"] in ("strict_fifo", "mtp_parity"), "Invalid scheduler settings")
    kv = 1835008 if long else 131072
    require(cfg["max_model_len"] in (4096, 262144) and cfg["max_num_seqs"] == 32
            and cfg["max_num_batched_tokens"] == (4096 if long else 2048)
            and cfg["kv_page_tokens"] == 128 and cfg["kv_pool_tokens"] == cfg["kv_admission_budget_tokens"] == kv,
            "Unexpected KV/slot profile")
    require(cfg["prefix_cache"] == long and cfg["prefix_cache_entries"] == (64 if long else None)
            and cfg["prefix_cache_policy"] == "lru", "Unexpected prefix profile")


def check_metrics(snapshot, cfg):
    # Effective HTTP config has no nested orthrus object. Verify the shared fields.
    runtime = snapshot["config"]
    keys = ("tp", "dp", "ep", "max_model_len", "max_num_seqs", "max_num_batched_tokens",
            "kv_page_tokens", "kv_pool_tokens", "kv_admission_budget_tokens",
            "mtp_draft_count", "prefix_cache", "prefix_cache_entries", "prefix_cache_policy")
    require(all(runtime[k] == cfg[k] for k in keys) and
            snapshot["prefix_cache_enabled"] == cfg["prefix_cache"], "Runtime profile changed")
    tp = snapshot["tp4"]
    spec, cache = tp["speculative"], tp["cache"]
    require(tp["state_slots"] == 32 and len(tp["memory"]) == 4 and
            cache["admission_budget_pages"] * cfg["kv_page_tokens"] == cfg["kv_admission_budget_tokens"]
            and cache["host_snapshot_spills"] == cache["host_snapshot_restores"] == 0
            and 0 <= cache["prefix_cache_hits_tokens"] <= cache["prefix_cache_queries_tokens"],
            "Unexpected TP4 cache or rank layout")
    require(spec["method"] == "orthrus" and spec["block_size"] == spec["draft_block_rows"] == 16
            and spec["candidates"] == 15 and spec["dynamic_width"]["widths"] == [4, 8, 16]
            and spec["capacity_fallbacks"] == spec["nonfinite_fallbacks"] == 0
            and spec["rounds"] >= 0 and spec["accepted"] >= 0 and spec["proposed"] >= 0
            and spec["closed_loop_calls"] >= 0 and spec["closed_loop_hits"] >= 0,
            "Unexpected clean-v2 speculative runtime")
    require(snapshot["requests"]["errors"] == 0, "Server error")
