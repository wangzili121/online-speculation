"""Native TP4 MTP3 comparison settings from the pinned serving documentation."""
import os

# docs/tp4-mtp3-interval.md: fused MTP3, compact verifier and upstream optimizations.
# TP4_MTP_FUSED_VERIFY is intentionally not enabled: the legacy per-request
# branch precedes fused_round in TP4MTPRuntime.decode, and adds another graph.
# It is not in the current documented 24+1 launch profile. A CLI check alone
# does not establish state-commit correctness or HBM headroom for their combination.
FLAGS = (
    "TP4_MTP_ALIGNED_PREFILL", "TP4_MTP_DECODE_BURST",
    "TP4_MTP_REUSE_SUBMITS", "TP4_MTP_REUSE_SINGLE_SUBMITS",
    "TP4_MTP_DRAFT_POOL", "TP4_MTP_VERIFY_COMM4", "TP4_MTP_VERIFY_COMMIT",
    "TP4_MTP_DRAFT_WINDOW", "TP4_MTP_FUSED_ROUND", "TP4_MTP_BATCH_VERIFY",
    "TP4_MTP_BATCH_DRAFT", "TP4_MTP_BATCH_SEED", "TP4_MTP_BATCH_ROUND",
    "TP4_MTP_BATCH_FINISH", "TP4_MTP_HISTORY_INPUTS", "TP4_MTP_WIDE_HISTORY",
    "TP4_MTP_FAST_METADATA", "TP4_MTP_COMPACT_VERIFY", "TP4_MTP_RESERVE_DOMAINS",
    "TP4_GROUPED_PREFILL", "TP4_REUSE_DECODE_BINDINGS", "TP4_SHORT_PAGE_ATTENTION",
    "TP4_LONG_BATCH_ATTENTION", "TP4_PAGED_HISTORY_NZ",
)


def enabled():
    return os.getenv("CORE_MTP_BACKEND", "vllm") == "pypto"


def flags(slots):
    result = dict.fromkeys(FLAGS, 1)
    result["TP4_MTP_WIDE_ROUND"] = int(slots == 32)
    return result


def counters(payload):
    tp4 = payload["tp4"]
    metrics = tp4.get("mtp") or tp4["cache"]["mtp"]
    if not metrics["enabled"] or metrics["draft_count"] != 3:
        raise ValueError("Expected native TP4 MTP3 counters")
    result = {name: int(metrics[key]) for name, key in
              (("rounds", "rounds"), ("proposed", "proposed_tokens"), ("accepted", "accepted_tokens"))}
    for key in ("target_replay_mismatches", "prefix_fallbacks", "prefix_restore_failures",
                "skipped_draft_tokens", "target_batch_launches", "draft_batch_launches",
                "full_32_verify_steps"):
        if key in metrics:
            result[key] = int(metrics[key])
    for key in ("errors", "cancelled"):
        if key in payload.get("requests", {}):
            result[key] = int(payload["requests"][key])
    return result
