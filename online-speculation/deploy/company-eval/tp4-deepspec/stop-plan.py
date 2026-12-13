"""Stop one standalone DeepSpec or Blueprint plan while preserving its results."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from prepare import DATASETS, plan_stage_dirs


def process_info(path):
    # The process name in /proc/PID/stat can contain spaces and parentheses.
    fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
    return fields[0], int(fields[1]), fields[19]


def within(path, root):
    return path == root or root in path.parents


def plans(root, suite):
    result = {}
    suite_bytes = suite.encode()
    for path in Path("/proc").glob("[0-9]*"):
        try:
            state, _, started = process_info(path)
            if state == "Z":
                continue
            argv = (path / "cmdline").read_bytes().split(b"\0")
            if (len(argv) < 2 or Path(os.fsdecode(argv[0])).name != "bash"
                    or Path(os.fsdecode(argv[1])).name not in ("run-plan.sh", "run.sh", "setup-aiperf.sh")):
                continue
            env = dict(item.split(b"=", 1) for item in (path / "environ").read_bytes().split(b"\0") if b"=" in item)
            if env.get(b"BENCH_PLAN") == suite_bytes and env.get(b"RUN_DIR"):
                directory = Path(os.fsdecode(env[b"RUN_DIR"])).resolve()
                if within(directory, root):
                    result[int(path.name)] = started
        except (OSError, ValueError):
            continue
    return result


def stop_processes(targets):
    for pid, started in targets.items():
        path = Path("/proc") / str(pid)
        try:
            if process_info(path)[2] == started:
                os.kill(pid, signal.SIGTERM)
        except (FileNotFoundError, ProcessLookupError):
            pass


def containers(root):
    ids = subprocess.check_output(["docker", "ps", "-q"], text=True).split()
    if not ids:
        return []
    # A client from an older launcher can be unlabelled but mounts its result directory.
    inspect = '{{.Id}}\t{{json .Config.Labels}}\t{{json .Mounts}}\t{{json .Args}}'
    listed = subprocess.run(["docker", "inspect", "-f", inspect, *ids], text=True, capture_output=True)
    selected, inspected = [], set()
    for line in listed.stdout.splitlines():
        identity, labels_text, mounts_text, args_text = line.split("\t")
        inspected.add(identity[:12])
        labels = json.loads(labels_text) or {}
        label = labels.get("qwen38.deepspec.run")
        if label and within(Path(label).resolve(), root):
            selected.append(identity)
            continue
        argv = json.loads(args_text) or []
        if any(Path(arg).name in ("bench.py", "blueprint.py", "blueprint-agentx.py") for arg in argv):
            mounts = json.loads(mounts_text) or []
            if any(within(Path(item["Source"]).resolve(), root) for item in mounts if item["Type"] == "bind"):
                selected.append(identity)
    if listed.returncode:
        still_live = subprocess.check_output(["docker", "ps", "-q"], text=True).split()
        if (set(ids) & set(still_live)) - inspected:
            raise RuntimeError("Could not inspect all running containers. Check Docker before restarting.")
    return selected


def plan_is_locked(root):
    try:
        with (root / ".plan.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def complete_natural_stage(root, concurrency):
    for stage in plan_stage_dirs(root, "deepspec-short-full"):
        if (stage / "fixture.json").is_file() and all(
            (stage / arm / dataset / f"c{active}.json").is_file()
            for arm in ("ar", "mtp3") for dataset in DATASETS for active in concurrency
        ):
            return stage
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    parser.add_argument("--suite", choices=("blueprint", "deepspec"), default="blueprint")
    parser.add_argument("--check-only", action="store_true", help="Check the directory without stopping any processes")
    parser.add_argument("--require-natural-baseline", metavar="CONCURRENCY",
                        help="Require the completed natural AR and MTP3 cells for these comma-separated values")
    args = parser.parse_args()
    root = args.result_directory.resolve()
    status = root / "status.tsv"
    if not status.is_file():
        parser.error(f"No plan status at {status}")
    stages = [line.split("\t", 1)[0] for line in status.read_text().splitlines()[1:]]
    prefixes = ("blueprint-", "agentx-") if args.suite == "blueprint" else ("deepspec-",)
    if not stages or any(not stage.startswith(prefixes) for stage in stages):
        parser.error(f"Expected a standalone {args.suite} plan with at least one recorded stage")
    if args.require_natural_baseline:
        concurrency = args.require_natural_baseline.split(",")
        if args.suite != "deepspec" or any(len(value) != 1 or value not in "12345678" for value in concurrency):
            parser.error("--require-natural-baseline requires DeepSpec concurrencies from 1 to 8")
        concurrency = sorted(set(concurrency) | {"1"})
        stage = complete_natural_stage(root, concurrency)
        if stage is None:
            parser.error(f"Natural AR and MTP3 results are incomplete for C{', C'.join(concurrency)} under {root}")
        print(f"Found all natural AR and MTP3 result files in {stage}", flush=True)
    if args.check_only:
        print(f"Verified standalone {args.suite} result directory: {root}")
        return

    deadline = time.monotonic() + 45
    seen_pids, seen_containers = set(), set()
    while True:
        targets = plans(root, args.suite)
        seen_pids.update(targets)
        stop_processes(targets)
        ids = containers(root)
        if ids:
            seen_containers.update(ids)
            subprocess.run(["docker", "stop", "--time", "20", *ids], check=False)
        if not plans(root, args.suite) and not containers(root) and not plan_is_locked(root):
            print(f"{args.suite} stopped: {root} ({len(seen_pids)} processes, {len(seen_containers)} containers).")
            return
        if time.monotonic() >= deadline:
            parser.error(f"{args.suite} is still running under {root}")
        time.sleep(1)


if __name__ == "__main__":
    main()
