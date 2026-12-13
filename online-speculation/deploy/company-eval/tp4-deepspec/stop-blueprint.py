"""Stop one standalone Blueprint plan while preserving its results."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def process_info(path):
    # The process name in /proc/PID/stat can contain spaces and parentheses.
    fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
    return fields[0], int(fields[1]), fields[19]


def within(path, root):
    return path == root or root in path.parents


def plans(root):
    result = {}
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
            if env.get(b"BENCH_PLAN") == b"blueprint" and env.get(b"RUN_DIR"):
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
        if any(Path(arg).name in ("blueprint.py", "blueprint-agentx.py") for arg in argv):
            mounts = json.loads(mounts_text) or []
            if any(within(Path(item["Source"]).resolve(), root) for item in mounts if item["Type"] == "bind"):
                selected.append(identity)
    if listed.returncode:
        still_live = subprocess.check_output(["docker", "ps", "-q"], text=True).split()
        if (set(ids) & set(still_live)) - inspected:
            raise RuntimeError("Could not inspect all running containers. Check Docker before restarting.")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    args = parser.parse_args()
    root = args.result_directory.resolve()
    status = root / "status.tsv"
    if not status.is_file():
        parser.error(f"No plan status at {status}")
    stages = [line.split("\t", 1)[0] for line in status.read_text().splitlines()[1:]]
    if not stages or any(not stage.startswith(("blueprint-", "agentx-")) for stage in stages):
        parser.error("Expected a standalone Blueprint plan with at least one recorded stage")

    deadline = time.monotonic() + 45
    seen_pids, seen_containers = set(), set()
    while True:
        targets = plans(root)
        seen_pids.update(targets)
        stop_processes(targets)
        ids = containers(root)
        if ids:
            seen_containers.update(ids)
            subprocess.run(["docker", "stop", "--time", "20", *ids], check=False)
        if not plans(root) and not containers(root):
            print(f"Blueprint stopped: {root} ({len(seen_pids)} processes, {len(seen_containers)} containers).")
            return
        if time.monotonic() >= deadline:
            parser.error(f"Blueprint is still running under {root}")
        time.sleep(1)


if __name__ == "__main__":
    main()
