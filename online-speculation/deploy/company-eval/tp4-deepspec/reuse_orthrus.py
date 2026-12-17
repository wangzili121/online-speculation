"""Copy completed stage-1 Orthrus measurements to an independent native-MTP3 result tree."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import core_profile
from prepare import digest, write_json


def load(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(f"Cannot reuse Orthrus: {message}")


def orth_profile(profile):
    return {k: v for k, v in profile.items() if k not in ("mtp_backend", "mtp_flags")}


def entry(root, relative, raw, profile):
    path = root / "orth-reuse.json"
    if not path.is_file():
        return None
    record = load(path)["reports"].get(str(relative))
    require(record and record["sha256"] == digest(raw), f"report changed: {relative}")
    require(orth_profile(profile) == orth_profile(record["profile"]), "Orthrus profile changed")
    return record


def identity(source, dest):
    old, new = load(source/"core-profile.json"), load(dest/"core-profile.json")
    require(old.get("mtp_backend", "vllm") == "vllm" and new.get("mtp_backend") == "pypto",
            "expected vLLM stage followed by native MTP3")
    require(orth_profile(old) == orth_profile(new), "Orthrus launch profile changed")
    for name in ("cpuset.txt", "head-conversion.json"):
        require((source/name).read_bytes() == (dest/name).read_bytes(), f"{name} differs")
    return old, new


def reuse(source, dest, cards, counts, head, launch):
    import bench
    old, profile = identity(source, dest)
    data = (dest/"fixture.json").read_bytes()
    require(data == (source/"fixture.json").read_bytes(), "frozen fixture differs")
    fixture = json.loads(data)
    plan = core_profile.capacity_plan(fixture, profile, counts)
    old_plan = load(source/"kv-effective.json")
    require(set(plan) == set(old_plan), "cell selection differs")
    old_launch = launch + "/core-" + digest((source/"core-profile.json").read_bytes())
    reports = {}
    for cell, planned in plan.items():
        historical = old_plan[cell]
        if historical["status"] != "READY":
            require(planned == historical or historical["reason"] == "vLLM KV capacity", f"{cell} changed")
            continue
        require(planned == historical, f"{cell} capacity differs")
        name, c = cell.split("/")
        rel = Path("orthrus") / name / f"{c}.json"
        raw = (source/rel).read_bytes()
        report = json.loads(raw)
        prov = report["provenance"]
        expected = dict(bench.result_header(data, fixture, False, cards, False), arm="orthrus",
                        dataset=name, concurrency=int(c[1:]), core_profile=old, launch=old_launch,
                        length_reference_sha256=None)
        if prov["output_policy"] == "fixed_mtp_length":
            base = (source/"mtp3"/name/f"{c}.json").read_bytes()
            require(prov["length_reference_sha256"] == digest(base), f"{cell} reference changed")
            require([r["completion_tokens"] for r in json.loads(base)["requests"]] ==
                    [r["completion_tokens"] for r in report["requests"]], f"{cell} output lengths differ")
            expected.update(output_policy="fixed_mtp_length", length_reference_sha256=digest(base))
        require(prov == expected, f"{cell} Orthrus provenance differs")
        inputs = [(r["id"], len(r["tokens"])) for r in fixture["rows"][name]]
        require(inputs == [(r["id"], r["prompt_tokens"]) for r in report["requests"]]
                and report["summary"]["requests"] == len(inputs)
                and report["summary"]["output_tokens"] > 0 and report["resources"], f"{cell} incomplete")
        require(prov["launch"].split("/")[2] == head, "Orthrus head differs")
        reports[str(rel)] = dict(sha256=digest(raw), profile=old, launch=old_launch)
        target = dest/rel
        require(not target.exists() or target.read_bytes() == raw, f"{rel} conflict")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(target)
    receipt = dict(source=str(source), reports=reports, plan=old_plan)
    path = dest/"orth-reuse.json"
    require(not path.exists() or load(path) == receipt, "resume receipt differs")
    write_json(path, receipt)
    print(f"Reused {len(reports)} Orthrus results from vLLM stage", flush=True)


def reuse_agentx(source, dest, cards, counts, head, launch):
    old, _ = identity(source, dest)
    old_arm = source/"orthrus"
    dep = load(old_arm/"deployment.json")
    expected_launch = launch + "/wave2-" + digest((source/"core-profile.json").read_bytes())
    require(dep["software"] == expected_launch and dep["head_sha256"] == head
            and dep["physical_cards"] == list(map(int, cards.split(","))), "AgentX deployment differs")
    require(load(old_arm/"trace.json") == load(dest/"agentx-trace.json"), "AgentX trace changed")
    target = dest/"orthrus"
    target.mkdir(exist_ok=True)
    for name in ("deployment.json","trace.json"):
        path = target/name
        require(not path.exists() or path.read_bytes() == (old_arm/name).read_bytes(), "AgentX copy conflict")
        shutil.copyfile(old_arm/name,path)
    for c in counts.split(","):
        rel = f"c{c}"
        cell = old_arm/rel
        require(load(cell/"validation.json").get("valid"), f"AgentX {rel} invalid")
        for name in ("command.json","validation.json","metrics-before.txt","metrics-after.txt",
                     "aiperf/profile_export_aiperf.json","aiperf/profile_export.jsonl"):
            src = cell/name
            if name.endswith(".jsonl") and not src.exists():
                continue
            dst = target/rel/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            require(not dst.exists() or dst.read_bytes() == src.read_bytes(), f"{rel} copy conflict")
            if not dst.exists():
                shutil.copyfile(src,dst)
    print(f"Reused Orthrus AgentX {counts} from vLLM stage",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("dest",type=Path)
    for name in ("cards","counts","head","launch"):
        p.add_argument(name)
    p.add_argument("--agentx",action="store_true")
    a=p.parse_args()
    if a.agentx:
        reuse_agentx(a.source,a.dest,a.cards,a.counts,a.head,a.launch)
    else:
        reuse(a.source,a.dest,a.cards,tuple(map(int,a.counts.split(","))),a.head,a.launch)
