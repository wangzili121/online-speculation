"""Stop only the two overnight drivers and their containers for one results root."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import time
from importlib import import_module

old = import_module("stop-plan")


def drivers(root):
    targets = {}
    for path in Path("/proc").glob("[0-9]*"):
        try:
            state, _, started = old.process_info(path)
            argv = (path / "cmdline").read_bytes().split(b"\0")
            env = dict(part.split(b"=", 1) for part in (path / "environ").read_bytes().split(b"\0") if b"=" in part)
            if state == "Z" or len(argv) < 2 or Path(os.fsdecode(argv[0])).name != "bash":
                continue
            if Path(os.fsdecode(argv[1])).name not in ("run-overnight.sh", "run-core.sh", "run.sh"):
                continue
            if env.get(b"RUN_DIR") and old.within(Path(os.fsdecode(env[b"RUN_DIR"])).resolve(), root):
                targets[int(path.name)] = started
        except (OSError, ValueError):
            continue
    return targets


def blocked(root):
    import fcntl
    for lane in ("deep", "long"):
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
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if not all((root / lane / "status.tsv").is_file() and (root / lane / "head-conversion.json").is_file()
               for lane in ("deep", "long")):
        parser.error("Expected the previous two-lane overnight results")
    print(f"Old drivers: {list(drivers(root))}; containers: {old.containers(root)}", flush=True)
    if args.check_only:
        return
    deadline = time.monotonic() + 120
    while True:
        old.stop_processes(drivers(root))
        ids = old.containers(root)
        if ids:
            subprocess.run(["docker", "stop", "--time", "20", *ids], check=False)
        if not drivers(root) and not old.containers(root) and not blocked(root):
            print(f"Stopped previous overnight run; saved reports retained: {root}")
            return
        if time.monotonic() >= deadline:
            parser.error("Previous overnight tasks still hold their locks; inspect before restarting")
        time.sleep(1)


if __name__ == "__main__":
    main()
