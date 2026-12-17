"""Stop selected overnight drivers and their containers for one results root."""
import argparse
import os
from pathlib import Path
import subprocess
import time
from importlib import import_module

old = import_module("stop-plan")


def drivers(root, lanes):
    targets = {}
    for path in Path("/proc").glob("[0-9]*"):
        try:
            state, _, started = old.process_info(path)
            argv = (path / "cmdline").read_bytes().split(b"\0")
            env = dict(part.split(b"=", 1) for part in (path / "environ").read_bytes().split(b"\0") if b"=" in part)
            if state == "Z" or len(argv) < 2:
                continue
            if not env.get(b"RUN_DIR"):
                continue
            executable = Path(os.fsdecode(argv[0])).name
            script = Path(os.fsdecode(argv[1])).name
            directory = Path(os.fsdecode(env[b"RUN_DIR"])).resolve()
            if executable == "flock":
                selected = any(old.within(directory, root / lane) for lane in lanes)
            elif executable not in ("bash", "sh"):
                selected = False
            elif script in ("run-overnight.sh", "run-retake.sh"):
                selected = (directory == root and len(argv) >= 3
                            and os.fsdecode(argv[2]) in lanes)
            elif script in ("run-core.sh", "run.sh"):
                selected = any(old.within(directory, root / lane) for lane in lanes)
            else:
                selected = False
            if selected:
                targets[int(path.name)] = started
        except (OSError, ValueError):
            continue
    return targets


def blocked(root, lanes):
    import fcntl
    for lane in lanes:
        path = root / lane / ".overnight.lock"
        if path.exists():
            with path.open("rb") as stream:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--lane", choices=("deep", "long", "both"), default="both")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    lanes = ("deep", "long") if args.lane == "both" else (args.lane,)
    if not all((root / lane / "status.tsv").is_file() and (root / lane / "head-conversion.json").is_file()
               for lane in lanes):
        parser.error("Expected the selected overnight result directories")

    def containers():
        return sorted({identity for lane in lanes for identity in old.containers(root / lane)})

    print(f"Lanes: {', '.join(lanes)}; old drivers: {list(drivers(root, lanes))}; containers: {containers()}", flush=True)
    if args.check_only:
        return
    deadline = time.monotonic() + 120
    while True:
        old.stop_processes(drivers(root, lanes))
        ids = containers()
        if ids:
            subprocess.run(["docker", "stop", "--time", "20", *ids], check=False)
        if not drivers(root, lanes) and not containers() and not blocked(root, lanes):
            print(f"Stopped {', '.join(lanes)}; saved reports retained: {root}")
            return
        if time.monotonic() >= deadline:
            parser.error("Previous overnight tasks still hold their locks; inspect before restarting")
        time.sleep(1)


if __name__ == "__main__":
    main()
