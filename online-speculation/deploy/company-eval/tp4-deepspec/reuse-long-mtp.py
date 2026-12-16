"""Verify and copy the original MTP3 reports for a grouped long W16 comparison."""

import argparse
import json
from pathlib import Path

import bench
import core_profile
from prepare import digest, write_json


def require(condition, reason):
    if not condition:
        raise ValueError(f"Cannot reuse MTP3: {reason}")


def load(path):
    return json.loads(path.read_bytes())


def reuse(source, dest, cards, counts, mtp_launch, head_hash):
    data = (dest / "fixture.json").read_bytes()
    require(data == (source / "fixture.json").read_bytes(), "fixture bytes differ")
    fixture = json.loads(data)
    plan_profile = load(dest / "core-profile.json")
    require(plan_profile["suite"] in (*core_profile.LONG, "deepspec") and plan_profile["cap"] in (7, 15)
            and not plan_profile["dual"], "expected grouped W8/W16")
    old_profile = dict(plan_profile, cap=22 - plan_profile["cap"])
    require(old_profile == load(source / "core-profile.json"), "W8 and W16 launch profiles differ beyond cap")
    require((source / "cpuset.txt").read_text() == (dest / "cpuset.txt").read_text(), "CPU placement changed")
    require((source / "head-conversion.json").read_bytes() == (dest / "head-conversion.json").read_bytes(),
            "the current Orthrus head differs from the W8 head")
    profile_data = (source / "core-profile.json").read_bytes()
    legacy_env = source / "core-k16.env"
    profile_hash = digest(profile_data)
    if legacy_env.is_file():
        hashes = (digest(legacy_env.read_bytes()), profile_hash)
        profile_hash = digest("".join(h + "\n" for h in hashes).encode())
    expected_launch = mtp_launch + "/core-" + profile_hash
    plan = core_profile.capacity_plan(fixture, plan_profile, counts)
    old_plan = load(source / "kv-effective.json")
    require(plan.keys() == old_plan.keys(), "capacity plans have different cells")
    payloads = {}
    for cell, entry in plan.items():
        historical = old_plan[cell]
        if historical["status"] != "READY":
            require(historical["status"] == "SKIPPED_KV" and
                    (historical == entry or (entry["status"] == "READY" and
                                             historical["reason"] == "vLLM KV capacity")), f"{cell} capacity changed")
            continue
        require(entry == historical, f"{cell} capacity changed")
        dataset, label = cell.split("/")
        relative = Path("mtp3") / dataset / f"{label}.json"
        path = source / relative
        raw = path.read_bytes()
        report = json.loads(raw)
        expected = dict(bench.result_header(data, fixture, False, cards, False), arm="mtp3", dataset=dataset,
                        concurrency=int(label[1:]), core_profile=old_profile, launch=expected_launch,
                        length_reference_sha256=None)
        require(report["provenance"] == expected, f"{cell} request or deployment settings changed")
        inputs = [(r["id"], len(r["tokens"])) for r in fixture["rows"][dataset]]
        measured = [(r["id"], r["prompt_tokens"]) for r in report["requests"]]
        summary = report["summary"]
        require(inputs == measured and summary["requests"] == len(inputs)
                and summary["output_tokens"] > 0 and summary["wall_s"] > 0, f"{cell} incomplete MTP3 records")
        old_orth = load(source / "orthrus" / dataset / f"{label}.json")
        require(old_orth["provenance"]["launch"].split("/")[2] == head_hash, f"{cell} Orthrus head digest changed")
        payloads[relative] = raw
    require(bool(payloads), "there are no completed MTP3 cells")
    receipt = dict(source=str(source), profile=old_profile, reports={str(k): digest(v) for k,v in payloads.items()})
    for path, raw in payloads.items():
        path = dest / path
        require(not path.exists() or path.read_bytes() == raw, f"conflicting saved report {path}")
    plan_path = dest / "kv-effective.json"
    receipt_path = dest / "long-mtp-reuse.json"
    require(not plan_path.exists() or load(plan_path) == old_plan, "conflicting saved capacity plan")
    require(not receipt_path.exists() or load(receipt_path) == receipt, "conflicting reuse receipt")
    for path, raw in payloads.items():
        path = dest / path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(path)
    write_json(plan_path, old_plan)
    write_json(receipt_path, receipt)
    print(f"Reused {len(payloads)} MTP3 cells from {source}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "dest"):
        parser.add_argument(name, type=Path)
    for name in ("cards", "counts", "mtp_launch", "head_hash"):
        parser.add_argument(name)
    args = parser.parse_args()
    reuse(args.source, args.dest, args.cards, tuple(map(int, args.counts.split(","))), args.mtp_launch, args.head_hash)
