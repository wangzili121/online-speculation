"""Reuse complete MTP3 cells, allowing a serving-only profile change and partial baselines."""
import argparse
import json
from pathlib import Path
import sys

import core_profile
from prepare import digest, write_json


def require(condition, reason):
    if not condition:
        raise ValueError(f"Cannot reuse MTP3: {reason}")


def load(path):
    return json.loads(path.read_bytes())


DYNAMIC_ORTHRUS_FIELDS = {"draft_window_tokens", "draft_window_policy", "compact_heap", "reserve_prefill",
                          "dynamic_block", "entropy_wave_packing"}


def comparable(profile, dynamic=False):
    excluded = {"cap", "draft_window_tokens", "draft_window_policy", "paged_history_nz", "dual", "paired_kv_pool"}
    if dynamic:
        excluded |= DYNAMIC_ORTHRUS_FIELDS
    if profile.get("mtp_backend") != "pypto":
        excluded.add("step")
    return {key: value for key, value in profile.items() if key not in excluded}


def entry(root, relative, raw, profile):
    path = root / "retake-mtp-reuse.json"
    if not path.exists():
        return None
    record = load(path)["reports"].get(str(relative))
    if record is not None:
        require(record["sha256"] == digest(raw), f"{relative} changed after reuse")
        require(comparable(record["profile"], profile.get("dynamic_block", False)) == comparable(profile, profile.get("dynamic_block", False)), f"{relative} profile changed")
        require(load(root / relative)["provenance"]["core_profile"] == record["profile"],
                f"{relative} provenance changed")
    return record


def reuse(source, dest, cards, counts, mtp_launch, head_hash, require_complete=False, allow_new_head=False):
    import bench

    data = (dest / "fixture.json").read_bytes()
    require(data == (source / "fixture.json").read_bytes(), "fixture differs")
    old_conversion = (source / "head-conversion.json").read_bytes()
    new_conversion = (dest / "head-conversion.json").read_bytes()
    if allow_new_head:
        require(require_complete and mtp_launch.endswith("/native-mtp3/tp4"),
                "new-head reuse requires a complete native MTP3 baseline")
    else:
        require(old_conversion == new_conversion, "checkpoint conversion differs")
    require((source / "cpuset.txt").read_bytes() == (dest / "cpuset.txt").read_bytes(), "CPU affinity differs")
    p, old = load(dest / "core-profile.json"), load(source / "core-profile.json")
    dynamic = p.get("dynamic_block", False)
    require(not dynamic or p.get("mtp_backend") == "pypto", "dynamic retake requires native MTP3")
    require(comparable(p, dynamic) == comparable(old, dynamic), "launch profiles differ beyond verifier width/draft window")
    if require_complete:
        if dynamic:
            require({k:v for k,v in p.items() if k not in DYNAMIC_ORTHRUS_FIELDS} ==
                    {k:v for k,v in old.items() if k not in DYNAMIC_ORTHRUS_FIELDS},
                    "dynamic-only retake changed a shared serving setting")
        else:
            require(p == old, "strict retake requires identical effective profile")
    fixture = json.loads(data)
    plan = core_profile.capacity_plan(fixture, p, counts)
    old_plan_path = source / "kv-effective.json"
    old_plan = load(old_plan_path) if old_plan_path.exists() else plan
    require(plan.keys() <= old_plan.keys(), "missing historical capacity cells")
    old_plan = {key: old_plan[key] for key in plan}
    if require_complete:
        require(old_plan_path.exists() and plan == old_plan, "strict retake selected capacity plan differs")
    old_launch = mtp_launch + "/core-" + digest((source / "core-profile.json").read_bytes())
    # Validate the old Orthrus head whenever any completed Orthrus report exists.
    if not allow_new_head:
        for path in source.glob("orthrus/*/c*.json"):
            require(load(path)["provenance"]["launch"].split("/")[2] == head_hash, "Orthrus head digest differs")
    copied = {}
    pending = 0
    for cell, planned in plan.items():
        historical = old_plan[cell]
        if historical["status"] != "READY":
            require(historical == planned or (planned["status"] == "READY" and
                    historical["status"] == "SKIPPED_KV" and historical["reason"] in ("vLLM KV capacity", "PyPTO MTP3 KV capacity")),
                    f"{cell} capacity differs")
            continue
        require(planned == historical, f"{cell} capacity differs")
        dataset, label = cell.split("/")
        relative = Path("mtp3") / dataset / f"{label}.json"
        path = source / relative
        if not path.exists():
            pending += 1
            continue
        require(old_plan_path.exists(), f"{cell} missing effective capacity evidence")
        raw = path.read_bytes()
        result = json.loads(raw)
        inherited = entry(source, relative, raw, old)
        measured_profile = inherited["profile"] if inherited else old
        launch = inherited["launch"] if inherited else old_launch
        require(launch.startswith(mtp_launch + "/core-"), f"{cell} MTP3 image differs")
        expected = dict(bench.result_header(data, fixture, False, cards, False), arm="mtp3",
                        dataset=dataset, concurrency=int(label[1:]), core_profile=measured_profile,
                        launch=launch, length_reference_sha256=None)
        require(result["provenance"] == expected, f"{cell} provenance differs")
        inputs = [(r["id"], len(r["tokens"])) for r in fixture["rows"][dataset]]
        summary = result["summary"]
        require(inputs == [(r["id"], r["prompt_tokens"]) for r in result["requests"]]
                and summary["requests"] == len(inputs) and summary["output_tokens"] > 0
                and summary["wall_s"] > 0 and result.get("resources"), f"{cell} incomplete")
        target = dest / relative
        require(not target.exists() or target.read_bytes() == raw, f"{cell} conflicts with destination")
        copied[str(relative)] = dict(sha256=digest(raw), profile=measured_profile, launch=launch)
    if require_complete:
        require(pending == 0, f"strict retake missing {pending} historical MTP3 cells")
    effective = dest / "kv-effective.json"
    if old_plan_path.exists():
        require(not effective.exists() or load(effective) == old_plan, "capacity changed on resume")
        write_json(effective, old_plan)
    receipt = dict(source=str(source), reports=copied)
    if allow_new_head:
        receipt.update(source_conversion_sha256=digest(old_conversion),
                       new_conversion_sha256=digest(new_conversion),
                       new_orthrus_head_sha256=head_hash)
    receipt_path = dest / "retake-mtp-reuse.json"
    require(not receipt_path.exists() or load(receipt_path) == receipt, "reuse receipt changed on resume")
    for relative in copied:
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_bytes((source / relative).read_bytes())
        tmp.replace(target)
    write_json(receipt_path, receipt)
    print(f"Reused {len(copied)} MTP3 cells; {pending} missing historical cells", file=sys.stderr)
    # Fresh cells might already be on disk following an interrupted retest.
    missing = any(not (dest / "mtp3" / d / f"{c}.json").exists()
                  for cell, e in old_plan.items() if e["status"] == "READY"
                  for d, c in [cell.split("/")])
    return "fill" if missing or not effective.exists() else "reuse"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "dest"):
        parser.add_argument(name, type=Path)
    for name in ("cards", "counts", "mtp_launch", "head_hash"):
        parser.add_argument(name)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--allow-new-head", action="store_true")
    args = parser.parse_args()
    print(reuse(args.source, args.dest, args.cards, tuple(map(int, args.counts.split(","))),
                args.mtp_launch, args.head_hash, args.require_complete, args.allow_new_head))
