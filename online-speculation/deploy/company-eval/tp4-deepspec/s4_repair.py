"""Recheck the v3 fixed-length pairs while the original supervisor continues running."""
import argparse
from collections import Counter
import fcntl
import os
from pathlib import Path
import tempfile
import time

import clean_v2
import night
import relay
from newtpf_phase0 import read, require
from newtpf_plan import sha256

REV = relay.FINAL_REV
ROOT = relay.initial.RESULTS / "eval-step200-v3-20261228"
EXTRA = {"README.md", "requirements.txt"}


def file_hashes(root):
    return {str(path.relative_to(root)): sha256(path) for path in root.rglob("*") if path.is_file()}


def candidate(work, info):
    """Rebuild only the comparator package. The original image and source remain untouched."""
    package = work / "candidate"
    if not package.exists():
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            source = Path(tmp) / "candidate"
            relay.fetch(REV, source)
            clean_v2.prepare(source, Path(info["head"]))
            hashes = file_hashes(source)
            require(set(hashes) == set(info["files"]) | EXTRA, "Unexpected candidate files")
            require(all(hashes[k] == v for k, v in info["files"].items()), "Candidate differs from measured code")
            night.save(work / "identity.json", dict(source=REV, measured=info["files"],
                       added={k: hashes[k] for k in sorted(EXTRA)}))
            source.rename(package)
    receipt = read(work / "identity.json")
    require(receipt["source"] == REV and receipt["measured"] == info["files"]
            and set(receipt["added"]) == EXTRA
            and file_hashes(package) == {**info["files"], **receipt["added"]}, "Repair package changed")


def verify_pair(root, point, manifest):
    group, name = point["group"], point["name"]
    for arm, path in zip(point["arms"], night.paired(group, point)):
        data = read(path)
        require(data["revision"] == manifest[arm] and data["arm"] == arm
                and data["training_step"] == 200 and data["group"] == group and data["tok_s"] > 0,
                "Invalid completed slot")
        directory = Path(data["directory"]).resolve(strict=True)
        require(directory.name == name, "Unexpected fixed point directory")
        validation = directory / "validation.json"
        require(read(validation)["passed"] is True, "Unvalidated measurement")
        if not directory.is_relative_to(root / "night" / group):
            receipt = next((item for item in manifest["reused_mtp3"] if item["name"] == name
                            and item["group"] == group and item["stage"] == "fixed"), None)
            require(arm == "mtp3" and receipt and sha256(path) == receipt["target_sha256"]
                    and sha256(validation) == receipt["validation_sha256"]
                    and directory.is_relative_to(relay.PRIOR / "night" / group), "Invalid baseline receipt")


def recheck(root, work, manifest, results, errors):
    for point in night.PLAN["fixed"]:
        name, group = point["name"], point["group"]
        if name in results or not all(p.is_file() for p in night.paired(group, point)):
            continue
        try:
            verify_pair(root, point, manifest)
            passed = night.compare(group, point, repair=work)
            status = "passed" if passed else "regression"
            if point["case"]["osl"] == 1:
                status = "ttft_only_" + status
        except Exception as exc:
            status = "inconclusive"
            errors[name] = str(exc)[:240]
        results[name] = status
        print(name, status, flush=True)
        night.save(work / "summary.json", dict(orthrus=REV, comparisons=results, errors=errors))


def main(follow):
    require(relay.initial.command("hostname", "-s") == "node7", "node7 only")
    root = ROOT.resolve(strict=True)
    manifest, info = read(root / "manifest.json"), read(root / "service-identity.json")
    require(manifest["orthrus"] == info["source"] == REV and info["training_step"] == 200
            and manifest["mtp3"] == relay.initial.MTP3 and manifest["blueprint"] == relay.initial.BLUEPRINT,
            "Unexpected campaign")
    relay.node.verify_blueprint(relay.node.BLUEPRINT, read(relay.node.HERE / "newtpf_blueprint.json"))
    os.environ["NIGHT_CLEAN_REV"] = REV
    night.configure("v3", 200, root)
    require(read(night.BASE / "matrix.json")["fixed"] == night.PLAN["fixed"], "Fixed matrix changed")
    work = root / "s4-repair"
    work.mkdir(exist_ok=True)
    with (work / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        candidate(work, info)
        summary = work / "summary.json"
        previous = read(summary) if summary.is_file() else {"comparisons": {}}
        results = {k: v for k, v in previous["comparisons"].items() if v != "inconclusive"}
        errors = {}
        while True:
            recheck(root, work, manifest, results, errors)
            if not follow or len(results) == len(night.PLAN["fixed"]) or (root / "final-summary.txt").is_file():
                break
            pid = (root / "night.pid").read_text().strip()
            if not (Path("/proc") / pid).exists():
                break
            time.sleep(30)
        print("S4", len(results), "/", len(night.PLAN["fixed"]), dict(Counter(results.values())))
        require(not errors, "See s4-repair/summary.json for inconclusive comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--follow", action="store_true", help="Watch for subsequent pairs without running benchmarks")
    main(parser.parse_args().follow)
