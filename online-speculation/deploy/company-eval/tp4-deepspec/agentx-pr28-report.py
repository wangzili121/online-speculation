"""Print compact AgentX statistics, retaining sampled resource coverage."""
import json
import sys
from pathlib import Path

data = json.loads((Path(sys.argv[1]) / "summary.json").read_text())

def fmt(value):
    return f"{value:.2f}" if isinstance(value, (int, float)) else "—"

columns = ["C", "backend", "valid", "KV_tokens", "output_tok/s", "TTFT_p50_ms", "TTFT_p95_ms",
           "TPOT_p50_ms", "TPOT_p95_ms", "accepted/round", "active_mean", "active_peak",
           "decode_batch_peak", "completed_decode_overlap_peak", "prefix_hit_pct", "sampled_peak_HBM_GiB", "completed", "vs_MTP3_pct", "submission_valid", "acceptance_length", "draft_accept_pct", "server_slots"]
cross_quartet = data.get("comparison_scope") == "historical_cross_quartet"
if cross_quartet:
    columns.append("physical_cards")
print(*columns, sep="\t")
for cell, arms in sorted(data["cells"].items()):
    for arm, result in sorted(arms.items()):
        metrics = result["metrics"]
        runtime = result.get("runtime_samples", {})
        validation = result["validation"]
        acceptance = result.get("acceptance") or {}
        def get(metric, key="avg"):
            return metrics.get(metric, {}).get(key)
        values = [data["deployments"][arm].get("pypto_kv_admission_tokens"),
                  get("output_token_throughput"), get("time_to_first_token", "p50"), get("time_to_first_token", "p95"),
                  get("time_per_output_token", "p50"), get("time_per_output_token", "p95"),
                  acceptance.get("accepted_per_request_round"), runtime.get("active_mean"), runtime.get("active_peak"),
                  runtime.get("max_decode_batch_size"), runtime.get("completed_decode_overlap_peak"), get("overall_usage_prompt_cache_read_pct"),
                  validation.get("peak_hbm_gib"), validation.get("completed"),
                  data["orthrus_gain_pct"].get(cell, {}).get("mtp3") if arm == "orthrus" else None]
        accepted = acceptance.get("accepted_per_request_round")
        proposed = acceptance.get("proposed")
        print(cell, arm, validation["valid"], *map(fmt, values), validation.get("submission_valid"),
              fmt(1 + accepted if accepted is not None else None),
              fmt(100 * acceptance["accepted"] / proposed if proposed else None),
              data["deployments"][arm]["max_active"],
              *([",".join(map(str, data["deployments"][arm]["physical_cards"]))] if cross_quartet else []), sep="\t")
