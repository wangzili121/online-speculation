"""Stop only an unfinished PR28 MTP3 C16 AgentX campaign, preserving C32 results."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from importlib import import_module

common = import_module("stop-plan")


def processes(root, stage):
    targets = {}
    for path in Path("/proc").glob("[0-9]*"):
        try:
            state, _, started = common.process_info(path)
            if state == "Z":
                continue
            argv = (path / "cmdline").read_bytes().split(b"\0")
            env = dict(item.split(b"=", 1) for item in (path / "environ").read_bytes().split(b"\0") if b"=" in item)
            directory = env.get(b"RUN_DIR")
            if not directory or len(argv) < 2:
                continue
            directory = Path(os.fsdecode(directory)).resolve()
            executable, script = (Path(os.fsdecode(arg)).name for arg in argv[:2])
            parent = (directory == root and executable == "bash" and script == "run-pr28-agentx.sh"
                      and env.get(b"AGENTX_CAMPAIGN", b"mtp3-only") == b"mtp3-only")
            child = common.within(directory, stage) and (
                executable in ("bash", "sh") and script in ("run-agentx.sh", "run.sh") or executable == "flock"
            )
            if parent or child:
                targets[int(path.name)] = started
        except (OSError, ValueError):
            continue
    return targets


def campaign_locked(root):
    with (root / ".agentx-campaign.lock").open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def stage_status(root, concurrency):
    rows = [line.split() for line in (root / "status.tsv").read_text().splitlines()]
    matches = [r[-1] for r in rows if len(r) == 5 and r[:2] == ["mtp3", f"C{concurrency}"]]
    return matches[-1] if matches else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    root = args.baseline.resolve()
    stage = root / "formal-c16/mtp3-run"
    c32 = root / "formal-c32/mtp3"
    deployment = json.loads((c32 / "deployment.json").read_text())
    validation = json.loads((c32 / "c32/validation.json").read_text())
    if (stage_status(root, 32) != "PASS" or not validation.get("valid")
            or validation.get("submission_valid") is not True or deployment.get("physical_cards") != [4,5,6,7]
            or not deployment.get("software", "").startswith("27b5d34e7ba4cc5dcc472c8e8fd0e436c82d43bf/")):
        parser.error("Cannot confirm completed PR28 C32 on physical cards 4–7")
    status = stage_status(root,16)
    if status not in ("RUNNING","STOPPED_BY_USER","PASS"):
        parser.error(f"Unexpected C16 stage status: {status}")
    if status == "PASS":
        print("C16 already completed; preserving both baselines.")
        return
    if not stage.is_dir():
        parser.error("Missing C16 stage directory")
    deadline = time.monotonic() + 120
    while True:
        common.stop_processes(processes(root, stage))
        ids = common.containers(stage)
        if ids:
            subprocess.run(["docker", "stop", "--time", "20", *ids], check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not processes(root, stage) and not common.containers(stage) and not campaign_locked(root):
            if stage_status(root,16) == "RUNNING":
                with (root / "status.tsv").open("a") as stream:
                    stream.write("mtp3\tC16\t1835008\t1800\tSTOPPED_BY_USER\n")
            print("Stopped only PR28 MTP3 C16; C32 baseline and partial C16 artifacts preserved.")
            return
        if time.monotonic() >= deadline:
            parser.error("C16 campaign still holds resources; no new run started")
        time.sleep(1)


if __name__ == "__main__":
    main()
