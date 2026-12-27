"""Queue a clean-v2 campaign on node7 or deliver a verified replay to node8."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tarfile
import tempfile
import time

import clean_v2
import night
import newtpf_node7 as node
from newtpf_phase0 import require, read
from newtpf_plan import sha256

initial = node.initial
PRIOR = initial.RESULTS / "eval-step200-clean-20261227"
SOURCE = "pypto-serving-qwen3.8-27B-tp4"
REPO = "https://github.com/wangzili121/Qwen3.8-27B.git"
NODE8 = "root@7.150.0.37"
BUNDLE = initial.WORK / "article50-node8-RJyVM3"
SCRIPTS = ("article_night.py", "clean_v2.py", "eval_runtime.py", "newtpf_articles.py",
           "newtpf_node7.py", "newtpf_phase0.py", "newtpf_phase1.py", "newtpf_plan.py",
           "native_mtp.py", "cpu_layout.py", "ultimate-compat.py")


def completed(prior):
    if not (prior / "final-summary.txt").is_file():
        return False
    rows = [json.loads(line) for line in (prior / "summary.jsonl").read_text().splitlines()]
    start = max(i for i, row in enumerate(rows) if row["name"] == "wait-phase1")
    latest = {(r["stage"], r["group"], r["name"]): r["status"] for r in rows[start:]}
    return (all(latest.get((s, "all", "stage")) in ("passed", "partial", "failed") for s in (3, 4))
            and all(latest.get((0, g, "release")) == "passed" for g in night.GROUPS))


@contextmanager
def handoff(prior):
    """Use the original supervisor's locks without creating or truncating any files."""
    paths = [initial.RUN / ".night.lock", initial.RUN / ".campaign.lock"]
    print("Waiting for S3/S4, campaign release and eight idle cards", flush=True)
    while True:
        with ExitStack() as stack:
            try:
                extra = [prior / name for name in (".night.lock", ".campaign.lock")
                         if (prior / name).exists()]
                for path in paths + extra:
                    handle = stack.enter_context(path.open("rb"))
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                if completed(prior):
                    try:
                        initial.idle()
                    except (RuntimeError, subprocess.CalledProcessError):
                        pass
                    else:
                        yield
                        return
        time.sleep(30)


def fetch(rev, dest):
    """Fetch the exact object, exporting only the service and its launch configuration."""
    clean_v2.revision(rev)
    dest.mkdir()
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        git = ["git", "-C", tmp]
        subprocess.run(git + ["init", "-q"], check=True)
        command = git + ["-c", "http.version=HTTP/1.1", "fetch", "--depth=1", "--no-tags", REPO, rev]
        for attempt in range(3):
            try:
                subprocess.run(command, check=True, timeout=600)
                break
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                if attempt == 2:
                    raise
                time.sleep(10 * (attempt + 1))
        require(initial.command(*git, "rev-parse", "FETCH_HEAD") == rev, "Serving revision mismatch")
        archive = Path(tmp) / "source.tar"
        subprocess.run(git + ["archive", "-o", str(archive), rev + ":" + SOURCE,
                              "serving", "configs", "run.sh", "pypto.pin", "launch_config.py"], check=True)
        with tarfile.open(archive) as t:
            for member in t:
                name = Path(member.name)
                require(not name.is_absolute() and ".." not in name.parts
                        and (member.isdir() or member.isfile()), "Unsafe serving archive member")
            t.extractall(dest)
    require((dest / "serving/orthrus/batch/warmup.py").is_file(), "Commit lacks graph warmup")
    require((dest / "pypto.pin").read_text().strip() == clean_v2.PIN, "Runtime pin mismatch")


def fixed_ttft(path, case):
    """AIPerf records arrive in completion order. Use dispatch timestamps instead."""
    samples = []
    with (path / "aiperf/profile_export.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            meta = row.get("metadata", row)
            if meta.get("benchmark_phase") == "warmup":
                continue
            samples.append((meta["request_start_ns"], row["metrics"]["time_to_first_token"]["value"]))
    require(len(samples) == case["requests"], "Incomplete profiling records")
    values = [v for _, v in sorted(samples)]
    c = case["concurrency"]
    return statistics.mean(values[:c]), statistics.mean(values[c:])


def scan(prior, plan):
    """Flag suspect first batches, never infer a spike from a missing record."""
    report = dict(prior=str(prior), min_excess_ms=1000, min_ratio=3, static=[], fixed=[], points=[])
    for key in ("static", "fixed"):
        for point in plan[key]:
            name, group = point["name"], point["group"]
            flagged = False
            for arm in point["arms"]:
                slot = prior / "night" / group / "done" / arm / (name + ".json")
                item = dict(stage=key, name=name, group=group, arm=arm)
                report["points"].append(item)
                try:
                    data = read(slot)
                    require(data["revision"] == plan[arm] and data["training_step"] == 200,
                            "Unexpected historical identity")
                    if key == "static":
                        first = data["first_batch_ttft_ms_mean"]
                        rest = data["remaining_ttft_ms_mean"]
                    else:
                        directory = Path(data["directory"]).resolve(strict=True)
                        require(directory.is_relative_to(prior.resolve()), "Outside prior results")
                        first, rest = fixed_ttft(directory, point["case"])
                    require(all(math.isfinite(v) and v > 0 for v in (first, rest)), "Invalid TTFT")
                    suspect = first >= 3 * rest and first - rest >= 1000
                    item.update(first_ms=first, remaining_ms=rest, suspect=suspect)
                    flagged |= suspect
                except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                    item.update(unavailable=type(exc).__name__)
            if flagged:
                report[key].append(name)
    return report


def prepare(args, prior, root):
    head_dir = args.head_dir.resolve(strict=True)
    raw = initial.head_identity(expected_step=args.step, head_dir=head_dir)
    night.verify_checkpoint(prior, raw)
    info = read(prior / "service-identity.json")
    head = Path(info["head"])
    meta = node.verify_head(head, raw, args.step)
    require(info["image"] == raw["image_id"] and info["source"] == night.PLAN["orthrus"]
            and read(prior / "head-conversion.json") == meta, "Prior runtime or TP2 receipt mismatch")
    subprocess.run(["bash", "setup.sh", "--check-runtime", info["image"]], cwd=node.HERE, check=True)
    node.verify_blueprint(node.BLUEPRINT, read(node.HERE / "newtpf_blueprint.json"))
    report = scan(prior, night.PLAN)
    print("Retest pairs", len(report["static"]), len(report["fixed"]),
          "unavailable arms", sum("unavailable" in p for p in report["points"]), flush=True)
    root.mkdir(mode=0o700)
    night.save(root / "retest.json", report)
    night.save(root / "manifest.json", dict(host="node7", head=raw, orthrus=args.orthrus_rev,
               mtp3=initial.MTP3, blueprint=initial.BLUEPRINT, prior=str(prior)))
    os.environ.update(NIGHT_CLEAN_REV=args.orthrus_rev, NIGHT_RUN_TAG="v2", NIGHT_STEP=str(args.step),
                      NIGHT_RESULTS_DIR=str(root), NIGHT_HEAD_DIR=str(head_dir), NIGHT_SUPPLEMENT="0",
                      **night.COMMON)
    initial.HEAD = head_dir
    night.configure("v2", args.step, root)
    for group in night.GROUPS:
        (night.BASE / group).mkdir(parents=True)
    (root / "night.pid").write_text(str(os.getpid()))
    (root / "night-path.txt").write_text(str(node.HERE) + "\n")
    node.SOURCE = root / "serving-origin"
    fetch(args.orthrus_rev, node.SOURCE)
    shutil.copytree(node.SOURCE, node.CANDIDATE)
    compatibility = clean_v2.prepare(node.CANDIDATE, head)
    files = {str(p.relative_to(node.CANDIDATE)): sha256(p)
             for p in node.CANDIDATE.rglob("*") if p.is_file()}
    night.save(root / "workload-plan.json", night.PLAN)
    night.save(root / "head-conversion.json", meta)
    night.save(root / "service-identity.json", dict(source=args.orthrus_rev, head=str(head),
               image=info["image"], training_step=args.step, input_rank_sha256=meta["input_rank_sha256"],
               compatibility=compatibility, files=files))
    return head, info["image"]


def run_stages(head, image):
    night.record(0, "all", "wait-phase1", "running")
    try:
        node.run_phase1(head, image)
        night.preflight()
        night.record(0, "all", "S0 384/384", "passed", training_step=night.STEP)
        night.record(1, "all", "stage", "skipped")
        results = [night.stage_run(2)]
        for stage, key in ((3, "static"), (4, "fixed")):
            if night.PLAN[key]:
                results.append(night.stage_run(stage))
            else:
                night.record(stage, "all", "stage", "skipped")
        require(all(status == "passed" for status in results), "See final-summary.txt for incomplete pairs")
    except Exception as exc:
        night.record(0, "all", "relay", "failed", error=type(exc).__name__)
        raise
    finally:
        summary = night.overview()
        (night.R / "final-summary.txt").write_text(summary + "\n")


def node7(args):
    require(args.step == 200, "Step 200 required for this handoff")
    clean_v2.revision(args.orthrus_rev)
    root = args.results_dir or initial.RESULTS / "eval-step200-v2-20261228"
    require(root.is_absolute() and root.parent.resolve() == initial.RESULTS.resolve()
            and not root.exists() and not root.is_symlink() and root.name.startswith("eval-step200-v2-"),
            "Use a fresh eval-step200-v2-* results directory")
    with handoff(PRIOR):
        night.check_ports()
        head, image = prepare(args, PRIOR, root)
        with night.lock(root / ".campaign.lock"):
            run_stages(head, image)


def package(rev, tmp):
    pkg = tmp / "pkg"
    scripts = pkg / "eval"
    scripts.mkdir(parents=True)
    fetch(rev, pkg / "source")
    for name in SCRIPTS:
        shutil.copy2(node.HERE / name, scripts / name)
    shutil.copy2(node.HERE.parent / "device_probe.py", pkg)
    (pkg / "revision.txt").write_text(rev + "\n")
    archive = tmp / "package.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(pkg.iterdir()):
            tar.add(path, arcname=path.name)
    return archive


def node8(rev):
    """Upload only source and scripts; verify before publishing a new tools directory."""
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", NODE8]
    target = BUNDLE / ("tools-clean-v2-" + rev)
    with tempfile.TemporaryDirectory(dir=initial.WORK) as tmp:
        archive = package(rev, Path(tmp))
        stage = initial.command(*ssh, 'test "$(hostname -s)" = node8 && mktemp -d ' +
                                str(BUNDLE / ".clean-v2.XXXXXX"))
        require(Path(stage).parent == BUNDLE and Path(stage).name.startswith(".clean-v2.")
                and Path(stage).name.removeprefix(".clean-v2.").isalnum(),
                "Unexpected node8 staging directory")
        subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                        str(archive), NODE8 + ":" + stage + "/"], check=True)
        script = """set -euo pipefail
cd "$1"
echo "$2  package.tgz" | sha256sum -c -
tar -xzf package.tgz
test "$(cat revision.txt)" = "$3"
python3 -B -c 'import sys; sys.path.insert(0,"eval"); import article_night'
test ! -e "$4"
mv -Tn "$1" "$4"
test ! -e "$1"
cd "$4"
nohup python3 -B -u eval/article_night.py replay --orthrus-rev "$3" </dev/null >replay.log 2>&1 &
echo "node8 PID=$! $4/replay.log"
"""
        subprocess.run(ssh + ["bash", "-s", "--", stage, sha256(archive), rev, str(target)],
                       input=script, text=True, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orthrus-rev", required=True, type=clean_v2.revision)
    parser.add_argument("--node8", action="store_true")
    parser.add_argument("--head-dir", type=Path)
    parser.add_argument("--step", type=int)
    parser.add_argument("--results-dir", type=Path)
    args = parser.parse_args()
    require(initial.command("hostname", "-s") == "node7", "Start on node7 only")
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    if args.node8:
        require(not any((args.step, args.head_dir, args.results_dir)), "node8 uses the frozen Step 500 bundle")
        node8(args.orthrus_rev)
    else:
        require(args.head_dir and args.step == 200, "Expected --head-dir and --step 200")
        node7(args)


if __name__ == "__main__":
    main()
