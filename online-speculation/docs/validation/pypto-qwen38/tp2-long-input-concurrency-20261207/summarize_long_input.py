"""Report exact same-card results and only interpolate within measured replay brackets."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

IDENTITY = (
    "native_release", "host", "cards", "tp", "max_num_seqs", "model_config_sha256",
    "model_index_sha256", "prompt_ids_sha256", "dataset_sha256", "input_lengths", "context",
    "max_num_batched_tokens", "tokens_per_request", "temperature", "ignore_eos", "prefill_cap",
    "async_scheduling",
)
BANDS = (1, 2, 3, 4, 8)


def sample(raw):
    fields = ("tok_s", "exact", "first_difference", "same_band_ar_difference", "accepted_per_round",
              "candidates", "pattern", "ttft_p50_ms", "tpot_p50_ms")
    item = {name: raw[name] for name in fields if name in raw}
    item["matches_serial_ar"] = item.pop("exact") and item["first_difference"] is None
    item["target_stage_ns"] = raw.get("target_stage_ns")
    return item


def estimate(replays, rate):
    by_candidates = defaultdict(list)
    for point in replays:
        if point["matches_serial_ar"]:
            by_candidates[point["candidates"]].append(point)
    estimates = {}
    for candidates, points in sorted(by_candidates.items()):
        points.sort(key=lambda p: p["accepted_per_round"])
        brackets = []
        for lo, hi in zip(points, points[1:]):
            x, y = lo["accepted_per_round"], hi["accepted_per_round"]
            if x < y and lo["tok_s"] <= rate < hi["tok_s"]:
                estimate = x + (y - x) * (rate - lo["tok_s"]) / (hi["tok_s"] - lo["tok_s"])
                brackets.append(dict(estimate=estimate, endpoints=[lo["pattern"], hi["pattern"]]))
        estimates[candidates] = {
            "lowest_observed_win": next((p["accepted_per_round"] for p in points if p["tok_s"] > rate), None),
            "interpolated_brackets": brackets,
        }
    return estimates


def summarize(root):
    docs = {role: json.loads((root / f"{role}.json").read_text()) for role in ("ar", "mtp3", "orthrus")}
    identity = {name: docs["ar"][name] for name in IDENTITY}
    for role, doc in docs.items():
        if any(doc[key] != value for key, value in identity.items()):
            raise ValueError(f"{role} used a different host, model, or request workload")
    by_band = defaultdict(lambda: {"replays": []})
    for role, doc in docs.items():
        for raw in doc["samples"]:
            band = by_band[raw["concurrency"]]
            item = sample(raw)
            if role == "orthrus" and raw["pattern"] != "real":
                band["replays"].append(item)
            else:
                band[role] = item
    for band in by_band.values():
        native = band.get("mtp3")
        if native is None or not native["matches_serial_ar"]:
            continue
        comparisons = list(band["replays"])
        if "orthrus" in band:
            comparisons.append(band["orthrus"])
        for item in comparisons:
            if item["matches_serial_ar"]:
                item["relative_to_mtp3_pct"] = 100 * (item["tok_s"] / native["tok_s"] - 1)
        band["crossover_by_max_candidates"] = estimate(band["replays"], native["tok_s"])
    return {
        "complete": all(doc.get("complete") for doc in docs.values()) and all(
            all(role in by_band[band] for role in docs) and len(by_band[band]["replays"]) >= 2 for band in BANDS),
        "identity": identity, "commits": {role: doc["release"] for role, doc in docs.items()},
        "crossover_reference": "native MTP3 and Orthrus must both match the same serial AR token sequence",
        "concurrencies": dict(by_band),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(summarize(parser.parse_args().root), indent=2))
