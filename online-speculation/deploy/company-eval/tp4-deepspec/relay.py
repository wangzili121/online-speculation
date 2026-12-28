"""Queue a clean-v2 campaign on node7 or deliver a verified replay to node8."""
import argparse
import copy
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
ANCHORS = {
    "static": ("throughput_32k-low_entropy/c32", "throughput_32k-high_entropy/c32", "longswe-128k/c8",
               "throughput_32k-high_entropy/c4", "throughput_100k-high_entropy/c16"),
    "fixed": ("cold-prefill-131072-c32",),
}
FINAL_REV = "8e516b695541a6b925a75abc7d75998eda8b4824"
QUICK = {
    "static": (
        "gsm8k/c4", "gsm8k/c16", "mt-bench/c16", "aime25/c16",
        "throughput_32k-low_entropy/c4", "throughput_32k-low_entropy/c16",
        "throughput_32k-high_entropy/c16",
        "math500/c32", "livecodebench/c32", "alpaca/c32", "arena-hard-v2/c16",
        "arena-hard-v2/c32", "throughput_32k-high_entropy/c4",
        "throughput_32k-high_entropy/c32", "throughput_100k-high_entropy/c16",
        "gsm8k/c1", "gsm8k/c8", "humaneval/c1", "throughput_32k-low_entropy/c1",
        "throughput_32k-low_entropy/c32", "longswe-32k/c1", "longswe-128k/c8",
    ),
    "fixed": ("initial-concurrency1-isl128", "cold-prefill-131072-c32",
              "warm-prefix-66560-c32", "normal-isl32768-concurrency32"),
}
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
def handoff(prior, *, direct=False):
    """Use the original supervisor's locks without creating or truncating any files."""
    paths = [initial.RUN / ".night.lock", initial.RUN / ".campaign.lock"]
    if not direct:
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
                require(not direct, "Campaign still holds the lock")
            else:
                if direct:
                    initial.idle()
                    night.check_ports()
                    for port in night.PORT.values():
                        night.wait_bind(port)
                    yield
                    return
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
                              "serving", "configs", "run.sh", "pypto.pin", "launch_config.py",
                              "README.md", "requirements.txt"], check=True)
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


def scan(prior, plan, mandatory=None):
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
    if mandatory:
        report["mandatory"] = mandatory
        for key, names in mandatory.items():
            available = {p["name"] for p in plan[key]}
            require(set(names) <= available, "Mandatory case missing from matrix")
            report[key] = [p["name"] for p in plan[key] if p["name"] in names or p["name"] in report[key]]
    return report


def checkpoint(prior, raw, step):
    """Bind the export to the historical receipt, or rebuild a missing Step 500 export."""
    receipt = prior / "service-identity.json"
    if (prior / "manifest.json").is_file() or step == 200:
        night.verify_checkpoint(prior, raw)
    if receipt.is_file() or step == 200:
        info = read(receipt)
        require(info["image"] == raw["image_id"] and info["source"] == night.PLAN["orthrus"],
                "Prior runtime or source mismatch")
        head = Path(info["head"])
        if head.is_dir() or step == 200:
            meta = node.verify_head(head, raw, step)
            require(read(prior / "head-conversion.json") == meta, "Prior TP2 receipt mismatch")
            return head, meta
    require(step == 500, "Missing Step 200 conversion")
    env = dict(os.environ, BENCH_STATE=str(node.STATE), PYPTO_IMAGE=raw["image_id"],
               MODEL_ROOT=str(node.MODEL), BENCH_PYTHON="python3")
    head = Path(subprocess.check_output(["bash", "prepare-head.sh", "--head-dir", raw["path"],
                                        "--step", "500"], env=env, cwd=node.HERE, text=True).strip())
    return head, node.verify_head(head, raw, step)


def full_plan(prior):
    report = dict(prior=str(prior), quick=QUICK, points=[])
    for key, count, quick_count in (("static", 74, 22), ("fixed", 15, 4)):
        names = [x["name"] for x in night.PLAN[key]]
        require(len(names) == len(set(names)) == count and
                len(QUICK[key]) == len(set(QUICK[key])) == quick_count and
                set(QUICK[key]) <= set(names), "Invalid final matrix: " + key)
        report[key] = names
    return report


def check_baseline(point, key, prior, data):
    """Validate only the historical MTP3 arm against this campaign's frozen inputs."""
    name, group = point["name"], point["group"]
    require(data["revision"] == initial.MTP3 and data["training_step"] == 200
            and data["arm"] == "mtp3" and data["group"] == group, "identity")
    rate = data["tok_s"]
    require(type(rate) in (float, int) and math.isfinite(rate) and rate > 0, "throughput")
    if key == "static":
        lengths = night.BASE / "lengths" / (point["dataset"] + ".json")
        require(data["lengths"] == sha256(lengths) and data["origin"] == "frozen"
                and data["output_len_diff"] == 0, "frozen_lengths")
        require(name != "gsm8k/c4", "cold_spike")
    else:
        directory = Path(data["directory"]).resolve(strict=True)
        require(directory.is_relative_to((prior / "night" / group).resolve())
                and directory.name == name, "validation_path")
        validation = directory / "validation.json"
        require(not validation.is_symlink() and read(validation)["passed"] is True, "validation")
    if key == "static" or "first_batch_ttft_ms_mean" in data:
        first, rest = data["first_batch_ttft_ms_mean"], data["remaining_ttft_ms_mean"]
        require(type(first) in (int, float) and math.isfinite(first) and first > 0, "invalid_ttft")
        if rest is None:
            require(key == "static" and data["requests"] == point["concurrency"], "missing_ttft")
        else:
            require(type(rest) in (int, float) and math.isfinite(rest) and rest > 0, "invalid_ttft")
            require(not (first >= 3 * rest and first - rest >= 1000), "cold_spike")
    if key == "fixed":
        return {"validation_sha256": sha256(validation)}
    return {"lengths_sha256": data["lengths"], "single_batch": rest is None}


def import_mtp3(prior):
    """Copy verified slots only. S2 and every Orthrus slot must be measured here."""
    manifest = read(night.R / "manifest.json")
    manifest.update(reused_mtp3_from=str(prior), reused_mtp3=[], rerun_mtp3=[])
    for key in ("static", "fixed"):
        for point in night.PLAN[key]:
            name, group = point["name"], point["group"]
            src = prior / "night" / group / "done" / "mtp3" / (name + ".json")
            dest = night.paired(group, point)[0]
            item = dict(stage=key, group=group, name=name, source=str(src))
            try:
                require(not src.is_symlink() and src.resolve(strict=True).is_relative_to(prior.resolve()),
                        "source_path")
                raw = src.read_bytes()
                data = json.loads(raw)
                item.update(check_baseline(point, key, prior, data))
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, OverflowError) as exc:
                item["reason"] = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
                manifest["rerun_mtp3"].append(item)
                continue
            require(not dest.exists(), "Unexpected existing MTP3 slot")
            night.save(dest, data)
            item.update(sha256=sha256(src), target_sha256=sha256(dest))
            manifest["reused_mtp3"].append(item)
    night.save(night.R / "manifest.json", manifest)
    print("MTP3 S3/S4 reused", len(manifest["reused_mtp3"]),
          "fresh", len(manifest["rerun_mtp3"]), flush=True)


def prepare(args, prior, root):
    head_dir = args.head_dir.resolve(strict=True)
    raw = initial.head_identity(expected_step=args.step, head_dir=head_dir)
    image = raw["image_id"]
    subprocess.run(["bash", "setup.sh", "--check-runtime", image], cwd=node.HERE, check=True)
    head, meta = checkpoint(prior, raw, args.step)
    node.verify_blueprint(node.BLUEPRINT, read(node.HERE / "newtpf_blueprint.json"))
    if getattr(args, "full_v3", False):
        report = full_plan(prior)
    else:
        report = (scan(prior, night.PLAN, ANCHORS) if args.step == 200
                  else dict(prior=str(prior), static=[], fixed=[], points=[]))
        if args.step == 200:
            # Historical lookup uses the original matrix. Only the new pair moves to 4567.
            report["retest_groups"] = {"throughput_100k-high_entropy/c16": "4567"}
    print("Planned pairs", len(report["static"]), len(report["fixed"]),
          "unavailable arms", sum("unavailable" in p for p in report["points"]), flush=True)
    root.mkdir(mode=0o700)
    night.save(root / "retest.json", report)
    night.save(root / "manifest.json", dict(host="node7", head=raw, orthrus=args.orthrus_rev,
               mtp3=initial.MTP3, blueprint=initial.BLUEPRINT, prior=str(prior)))
    tag = "v3" if "quick" in report else "v2"
    os.environ.update(NIGHT_CLEAN_REV=args.orthrus_rev, NIGHT_RUN_TAG=tag, NIGHT_STEP=str(args.step),
                      NIGHT_RESULTS_DIR=str(root), NIGHT_HEAD_DIR=str(head_dir), NIGHT_SUPPLEMENT="0",
                      **night.COMMON)
    initial.HEAD = head_dir
    os.environ.pop("NIGHT_PHASE", None)
    night.configure(tag, args.step, root)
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
               image=image, training_step=args.step, input_rank_sha256=meta["input_rank_sha256"],
               compatibility=compatibility, files=files))
    if "quick" in report:
        night.reuse_lengths()
        import_mtp3(prior)
    return head, image


def run_full():
    """Keep one complete matrix on disk, with disjoint phase filters in every worker."""
    results = []
    for phase, stages in (("quick", (3, 4)), ("agentx", (2,)), ("remaining", (3, 4))):
        os.environ["NIGHT_PHASE"] = phase
        night.save(night.R / "progress.json", dict(phase=phase, results=results))
        for stage in stages:
            status = night.stage_run(stage)
            results.append(dict(phase=phase, stage=stage, status=status))
            night.save(night.R / "progress.json", dict(phase=phase, results=results))
    os.environ.pop("NIGHT_PHASE", None)
    night.save(night.R / "progress.json", dict(phase="complete", results=results))
    return [row["status"] for row in results]


def run_stages(head, image, *, full_v3=False):
    night.record(0, "all", "wait-phase1", "running")
    try:
        node.run_phase1(head, image)
        night.preflight()
        night.record(0, "all", "S0 384/384", "passed", training_step=night.STEP)
        night.record(1, "all", "stage", "skipped")
        if full_v3:
            results = run_full()
        else:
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
        if full_v3 and (night.R / "progress.json").is_file():
            progress = read(night.R / "progress.json")
            manifest = read(night.R / "manifest.json")
            summary += f"\nMTP3 S3/S4 reused={len(manifest['reused_mtp3'])} fresh={len(manifest['rerun_mtp3'])}"
            summary += "\n" + " ".join(
                f"{row['phase']}/S{row['stage']}={row['status']}" for row in progress["results"])
        (night.R / "final-summary.txt").write_text(summary + "\n")


def node7(args):
    clean_v2.revision(args.orthrus_rev)
    steps = getattr(args, "steps", None) or (args.step,)
    full_v3 = getattr(args, "full_v3", False)
    require(steps in ((200,), (500,), (200, 500)), "Expected 200, 500 or 200,500")
    if full_v3 or args.orthrus_rev == FINAL_REV:
        require(full_v3 and steps == (200,) and args.orthrus_rev == FINAL_REV,
                "Final campaign requires --full-v3 and Step 200")
    require(len(steps) == 1 or not (args.head_dir or args.results_dir),
            "Dual runs use the two standard head and results directories")
    jobs = []
    for step in steps:
        prefix = f"eval-step{step}-" + ("v3-" if full_v3 else "v2-")
        root = args.results_dir or initial.RESULTS / (prefix + "20261228")
        require(root.is_absolute() and root.parent.resolve() == initial.RESULTS.resolve()
                and not root.exists() and not root.is_symlink() and root.name.startswith(prefix),
                "Use a fresh " + prefix + "* results directory")
        head_dir = args.head_dir or initial.WORK.parent / f"best_tpf_draft_step_{step}"
        job = argparse.Namespace(step=step, head_dir=head_dir, orthrus_rev=args.orthrus_rev, full_v3=full_v3)
        jobs.append((job, PRIOR if step == 200 else initial.RUN, root))
    failed = []
    matrix = night.PLAN
    with handoff(PRIOR, direct=full_v3):
        for job, prior, root in jobs:
            night.check_ports()
            initial.idle()
            # Each weight starts from the full matrix, not the preceding filtered plan.
            night.PLAN = copy.deepcopy(matrix)
            print("Step", job.step, root, flush=True)
            try:
                head, image = prepare(job, prior, root)
                with night.lock(root / ".campaign.lock"):
                    run_stages(head, image, full_v3=full_v3)
            except Exception as exc:
                failed.append(job.step)
                print("Step", job.step, "failed", night.brief(exc), flush=True)
                if len(jobs) == 1:
                    raise
    require(not failed, "Incomplete steps: " + str(failed))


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


def transfer_head(tmp):
    """Read the existing TP2 export and its receipt without starting a service on node7."""
    raw = read(PRIOR / "manifest.json")["head"]
    head, meta = checkpoint(PRIOR, raw, 200)
    receipt = tmp / "tp4.json"
    night.save(receipt, raw)
    files = [receipt, head / "conversion.json", head / "manifest.json"]
    files.extend(head / name for name in sorted(meta["rank_sha256"]))
    require(all(p.is_file() and not p.is_symlink() for p in files), "Invalid TP2 transfer files")
    return files


def node8(rev, steps=(500,)):
    """Publish separate tools directories and start one lock-owning replay supervisor."""
    require(steps in ((200,), (500,), (500, 200)), "Expected 200, 500 or 500,200")
    require(rev != FINAL_REV or steps == (200,), "Final revision requires Step 200 only")
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", NODE8]
    target = BUNDLE / ("tools-clean-v2-" + rev)
    with tempfile.TemporaryDirectory(dir=initial.WORK) as tmp:
        archive = package(rev, Path(tmp))
        files = transfer_head(Path(tmp)) if 200 in steps else []
        stage = initial.command(*ssh, 'test "$(hostname -s)" = node8 && mktemp -d ' +
                                str(BUNDLE / ".clean-v2.XXXXXX"))
        require(Path(stage).parent == BUNDLE and Path(stage).name.startswith(".clean-v2.")
                and Path(stage).name.removeprefix(".clean-v2.").isalnum(),
                "Unexpected node8 staging directory")
        subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                        str(archive), *map(str, files), NODE8 + ":" + stage + "/"], check=True)
        checksums = "".join(f"{sha256(p)}  {p.name}\n" for p in [archive, *files])
        script = """set -euo pipefail
cd "$1"
sha256sum -c - <<'CHECKSUMS'
""" + checksums + """CHECKSUMS
first=${2%%,*}
for step in ${2//,/ }; do
    test ! -e "$4-step$step"
done
mkdir "step$first"
tar -xzf package.tgz -C "step$first"
test "$(cat "step$first/revision.txt")" = "$3"
python3 -B -c 'import sys; sys.path.insert(0,sys.argv[1]+"/eval"); import article_night' "step$first"
if [[ "$2" = 500,200 ]]; then
    cp -a step500 step200
fi
if [[ "$2" = 200 || "$2" = 500,200 ]]; then
    mkdir step200/head
    mv tp4.json manifest.json conversion.json rank0.safetensors rank1.safetensors step200/head/
    python3 -B -c 'import sys; sys.path.insert(0,"step200/eval"); import newtpf_node7 as n; h=n.Path("step200/head"); n.verify_head(h,n.read(h/"tp4.json"),200)'
fi
for step in ${2//,/ }; do
    mv -Tn "step$step" "$4-step$step"
    test ! -e "step$step"
done
cd "$4-step$first"
nohup python3 -B -u eval/article_night.py replay --orthrus-rev "$3" --steps "$2" </dev/null >replay.log 2>&1 &
echo "node8 PID=$! $4-step$first/replay.log"
"""
        subprocess.run(ssh + ["bash", "-s", "--", stage, ",".join(map(str, steps)), rev, str(target)],
                       input=script, text=True, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orthrus-rev", required=True, type=clean_v2.revision)
    parser.add_argument("--node8", action="store_true")
    parser.add_argument("--full-v3", action="store_true", help="Direct Step 200 full matrix on node7")
    parser.add_argument("--head-dir", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--step", type=int, choices=(200, 500))
    group.add_argument("--steps", choices=("200", "500", "200,500", "500,200"))
    parser.add_argument("--results-dir", type=Path)
    args = parser.parse_args()
    require(initial.command("hostname", "-s") == "node7", "Start on node7 only")
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    if args.steps:
        args.steps = tuple(map(int, args.steps.split(",")))
    if args.node8:
        require(not any((args.step, args.head_dir, args.results_dir, args.full_v3)), "node8 uses the sealed checkpoints")
        node8(args.orthrus_rev, args.steps or (500,))
    else:
        require(args.steps or args.step, "Expected --steps 200,500 or a single --step")
        node7(args)


if __name__ == "__main__":
    main()
