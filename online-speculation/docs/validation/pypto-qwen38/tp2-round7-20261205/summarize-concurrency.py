"""Summarize fixed-wave crossover with explicit output parity and no extrapolation."""

from collections import defaultdict
import json
from pathlib import Path
import sys


IDENTITY = (
    "native_release", "host", "cards", "tp", "max_num_seqs", "model_config_sha256",
    "model_index_sha256", "prompt_ids_sha256", "dataset_sha256", "input_lengths",
    "context", "max_num_batched_tokens", "tokens_per_request", "temperature",
    "ignore_eos", "prefill_cap", "async_scheduling",
)


def load(directory, name):
    return json.loads((directory / (name + ".json")).read_text())


def report(contenders, baseline):
    valid = sorted((row["accepted_per_round"], row["tok_s"]) for row in contenders if row.get("exact"))
    winners = [(accepted, rate) for accepted, rate in valid if rate > baseline]
    crossover = None
    if winners:
        upper_x, upper_y = winners[0]
        losing = [(x, y) for x, y in valid if y < baseline and x < upper_x]
        if losing:
            lower_x, lower_y = losing[-1]
            crossover = lower_x + (baseline - lower_y) * (upper_x - lower_x) / (upper_y - lower_y)
    return dict(
        validated_points=valid,
        first_win=winners[0] if winners else None,
        best_tested_acceptance=max((x for x, _ in valid), default=None),
        estimate=crossover,
    )


def summarize(directory, include_full):
    ar, mtp, orth = [load(directory, name) for name in ("ar", "mtp3", "orthrus")]
    assert all(item[key] == ar[key] for item in (mtp, orth) for key in IDENTITY)
    reference = {(row["concurrency"], row["rolling"]): row for row in mtp["samples"]}
    ar_rows = {(row["concurrency"], row["rolling"]): row for row in ar["samples"]}
    arms = defaultdict(list)
    for row in orth["samples"]:
        arms[row["concurrency"], row["rolling"]].append(row)
    if include_full:
        full = load(directory / "full-draft", "orthrus")
        assert all(full[key] == ar[key] for key in IDENTITY)
        for row in full["samples"]:
            if row["draft_group_width"] == 8:
                arms[row["concurrency"], row["rolling"]].append(row)
    output = []
    for shape in sorted(arms):
        native = reference.get(shape)
        if native is None:
            continue
        baseline = native["tok_s"]
        samples = arms[shape]
        same_outputs = native["outputs"] == ar_rows[shape]["outputs"]
        controlled = [row for row in samples if
                      row["pattern"] in ("near", "low", "high")
                      and row.get("grouped", row.get("draft_group_width") == 8)
                      and row.get("candidates", 7) == 7]
        by_path = defaultdict(list)
        for row in controlled:
            key = ("grouped-four" if "draft_group_width" not in row else
                   "grouped-eight-wide" if row["wide_verify_projections"] else "grouped-eight")
            by_path[key].append(row)
        near = [row for row in controlled if row["pattern"] == "near" and row.get("exact")]
        highest_near = max(near, key=lambda row: row["tok_s"], default=None)
        output.append(dict(
            concurrency=shape[0], rolling=shape[1], ar_tok_s=ar_rows[shape]["tok_s"],
            mtp3_tok_s=baseline, mtp3_exact=same_outputs, mtp3_difference=native.get("first_difference"),
            near_acceptance=None if highest_near is None else highest_near["accepted_per_round"],
            near_tok_s=None if highest_near is None else highest_near["tok_s"],
            crossover_by_path={path: report(rows, baseline) for path, rows in by_path.items()}
            if same_outputs else {},
        ))
    (directory / "summary.json").write_text(json.dumps(
        dict(complete=ar["complete"] and mtp.get("complete", False) and orth["complete"],
             cards=orth["cards"], cases=output), indent=2) + "\n")
    for row in output:
        print(row["concurrency"], "rolling" if row["rolling"] else "wave", round(row["mtp3_tok_s"], 2),
              row["mtp3_exact"], row["near_acceptance"], row["near_tok_s"], row["crossover_by_path"])


if __name__ == "__main__":
    location = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    summarize(location, (location / "full-draft" / "orthrus.json").is_file())
