"""Freeze and inspect the fresh node7 paired workload before launching any phase."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from newtpf_phase0 import BLUEPRINT, HEAD, MTP3, ORTHRUS, RUN, read, require, write

GROUPS = {"0123": [0, 1, 2, 3], "4567": [4, 5, 6, 7]}
COUNTS = (1, 4, 8, 16, 32)
SUITES = {
    "deepspec": ("gsm8k", "math500", "aime25", "humaneval", "mbpp", "livecodebench",
                 "mt-bench", "alpaca", "arena-hard-v2"),
    "speed": ("throughput_32k-low_entropy", "throughput_32k-high_entropy",
              "throughput_100k-low_entropy", "throughput_100k-high_entropy"),
    "longswe": ("longswe-32k", "longswe-64k", "longswe-128k"),
}
SKIPS = {("aime25", 32), ("throughput_100k-low_entropy", 32),
         ("throughput_100k-high_entropy", 32), ("longswe-64k", 32),
         ("longswe-128k", 16), ("longswe-128k", 32)}


def profile(long):
    return dict(tp=4, dp=1, ep=1, dtype="bfloat16", slots=32,
                context=262144 if long else 4096, batch=4096 if long else 2048,
                page=128, kv_pool=1835008 if long else 131072,
                kv_admission=1835008 if long else 131072,
                prefix_entries=64 if long else 0, prefix_policy="lru",
                queue_timeout_s=0, device_timeout_s=120)


def pair(group, name, **kwargs):
    return dict(name=name, group=group, cards=GROUPS[group],
                arms=["mtp3", "orthrus"], **kwargs)


def plan():
    os.environ.update(CORE_PR28="1", CORE_PR27="1", CORE_MTP_BACKEND="pypto")
    import blueprint
    import native_mtp
    require(blueprint.REVISION == BLUEPRINT, "Blueprint pin mismatch")
    cases = blueprint.cells([32], 32)
    fixed = []
    for entry in cases:
        if entry["profile"] == "preflight" or "skip" in entry:
            continue
        group = "0123" if len(fixed) % 2 == 0 else "4567"
        fixed.append(pair(group, entry["label"], case=entry, profile=profile(True),
                          restart_before=entry["profile"] == "cold"))
    require(len(fixed) == 15, "unexpected fixed-length matrix")
    windows = [pair("0123", "agentx-1800", duration_s=1800, profile=profile(True)),
               pair("4567", "agentx-3600", duration_s=3600, profile=profile(True))]
    windows[0]["arms"].append("orthrus-strict_fifo")
    for w in windows:
        w.update(scenario="inferencex-agentx-mvp", dataset=blueprint.AGENTX_DATASET,
                 seed=20260707, cache_bust="first_turn_prefix", concurrency=32,
                 ignore_eos=True, warmup_excluded=True, require_submission_valid=True)
    static = []
    for suite, datasets in SUITES.items():
        for i, dataset in enumerate(datasets):
            for c in COUNTS:
                if (dataset, c) in SKIPS:
                    continue
                group = "0123" if (i + COUNTS.index(c)) % 2 == 0 else "4567"
                static.append(pair(group, dataset + "/c" + str(c), suite=suite,
                                   dataset=dataset, concurrency=c, ignore_eos=True,
                                   profile=profile(suite != "deepspec")))
    # Swap whole paired cells to balance the two groups, preserving suite order.
    for suite in SUITES:
        subset = [x for x in static if x["suite"] == suite]
        while sum(x["group"] == "0123" for x in subset) != len(subset) // 2:
            source = "0123" if sum(x["group"] == "0123" for x in subset) > len(subset)//2 else "4567"
            target = "4567" if source == "0123" else "0123"
            cell = next(x for x in reversed(subset) if x["group"] == source)
            cell.update(group=target, cards=GROUPS[target])
    require(len(static) == 74 and sum(x["group"] == "0123" for x in static) == 37, "static split")
    return dict(blueprint=BLUEPRINT, orthrus=ORTHRUS, mtp3=MTP3, groups=GROUPS,
                mtp3_flags={"long": native_mtp.flags(32, 4096), "short": native_mtp.flags(32, 2048)},
                orth_flags=dict(ORTHRUS_DYNAMIC_BLOCK=1, ORTHRUS_ENTROPY_WAVE_PACKING=1,
                                TP4_PAGED_HISTORY_NZ=1, TP4_ORTHRUS_COMPACT_HEAP=1,
                                TP4_ORTHRUS_SHARDED_EMBEDDING=1, TP4_ORTHRUS_HOST_PREFIX_MIRROR=0,
                                TP4_ORTHRUS_RESERVE_PREFILL=0),
                fixed=fixed, windows=windows, static=static,
                skipped=sorted(SKIPS), historical_performance_reuse=False)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_inputs(root, blueprint_root, head_dir=HEAD):
    receipt = read(root / "manifest.json")
    require(all(receipt[k] == v for k, v in (("orthrus", ORTHRUS), ("mtp3", MTP3), ("blueprint", BLUEPRINT))),
            "campaign pin mismatch")
    require(subprocess.check_output(["git", "-C", str(blueprint_root), "rev-parse", "HEAD"], text=True).strip()
            == BLUEPRINT, "unexpected Blueprint checkout")
    subprocess.run(["git", "-C", str(blueprint_root), "diff", "--quiet", "HEAD", "--", "validation",
                    "scripts/evidence.py"], check=True)
    for shard in receipt["head"]["shards"]:
        require(sha256(head_dir / shard["name"]) == shard["sha256"], "weight changed: " + shard["name"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", type=Path, metavar="BLUEPRINT_ROOT")
    parser.add_argument("--head-dir", type=Path, default=HEAD)
    parser.add_argument("--results-dir", type=Path, default=RUN)
    args = parser.parse_args()
    matrix = plan()
    if args.freeze:
        check_inputs(args.results_dir, args.freeze, args.head_dir)
        dest = args.results_dir / "workload-plan.json"
        if dest.exists():
            require(read(dest) == json.loads(json.dumps(matrix)), "frozen workload changed")
        else:
            write(dest, matrix)
    print("fixed", len(matrix["fixed"]), "AgentX", [w["duration_s"] for w in matrix["windows"]])
    for group in GROUPS:
        print(group, {s: sum(x["suite"] == s and x["group"] == group for x in matrix["static"]) for s in SUITES})
