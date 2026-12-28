"""Stop only the abandoned node7 Step 200 campaign and its SHA_1 relay."""
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

WORK = Path("/workspace/models/wangzili/orthrus-eval-work")
RESULTS = WORK / "results"
OLD = RESULTS / "eval-step200-clean-20261227"
SHA1 = "b861e8dc09e904c3c461ffbfb4b754029ed6fc3e"
RELAY = WORK / ("relay-" + SHA1 + ".kRYPNI")
PID = 3949933
GROUPS = ("0123", "4567")


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def read(path):
    return json.loads(path.read_text())


def argv(pid):
    try:
        return (Path("/proc") / str(pid) / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
    except FileNotFoundError:
        return []


def supervisor(pid, script, action):
    args = argv(pid)
    if not args or not args[0]:
        return False
    require(Path(args[0]).name.startswith("python"), "Unexpected supervisor executable")
    cwd = Path("/proc") / str(pid) / "cwd"
    matches = [i for i, arg in enumerate(args) if Path(arg).name == script.name
               and (cwd / arg).resolve() == script.resolve()]
    require(len(matches) == 1 and args[matches[0]+1:matches[0]+1+len(action)] == action,
            "Supervisor identity mismatch: " + str(pid))
    return True


def units(roots):
    """night.py unit workers use separate sessions and may outlive their supervisor."""
    targets = {("NIGHT_RESULTS_DIR=" + str(p)).encode() for p in roots}
    for proc in Path("/proc").glob("[0-9]*"):
        pid = int(proc.name)
        args = argv(pid)
        if not any(Path(a).name == "night.py" and args[i+1:i+2] == ["unit"]
                   for i, a in enumerate(args)):
            continue
        try:
            env = (proc / "environ").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if targets.intersection(env):
            yield pid


def stop(pid):
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(50):
        if not any(argv(pid)):
            return
        time.sleep(.2)
    raise RuntimeError("Still running after SIGTERM: " + str(pid))


def labels(roots):
    for root in roots:
        for g in GROUPS:
            yield "newtpf.overnight=" + str(root / "night" / g)
            yield "qwen38.deepspec.run=" + str(root / "phase1" / g)


def containers(label):
    return subprocess.check_output(["docker", "ps", "-aq", "--filter", "label=" + label],
                                   text=True, timeout=20).split()


def stop_containers(roots):
    for label in labels(roots):
        for cid in containers(label):
            # Docker --rm can remove a container as its process exits.
            rc = subprocess.run(["docker", "stop", "-t", "45", cid], timeout=65,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
            if cid in containers(label):
                require(rc == 0, "Failed to stop scoped container")
                # --rm can win the race between the second listing and docker rm.
                # The final scoped listing is authoritative even after a nonzero rm.
                subprocess.run(["docker", "rm", cid], timeout=30,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        require(not containers(label), "Old container still present: " + label)


def idle():
    for _ in range(30):
        info = subprocess.check_output(["npu-smi", "info"], text=True, timeout=25)
        empty = set(re.findall(r"No running processes found in NPU (\d+)\b", info))
        if set(map(str, range(8))) <= empty:
            print("node7 8/8 NPU 空闲")
            return
        time.sleep(2)
    raise RuntimeError("NPU still busy; inspect before starting")


def main():
    require(os.uname().nodename.split(".")[0] == "node7", "node7 only")
    require(int((RELAY / "node7.pid").read_text()) == PID, "Unexpected relay PID")
    manifest = read(OLD / "manifest.json")
    require(manifest["orthrus"].startswith("8688d83") and manifest["head"]["training_step"] == 200,
            "Unexpected old campaign")
    old_pid = int((OLD / "night.pid").read_text())
    require(old_pid > 1, "Invalid PID")
    old_script = Path((OLD / "night-path.txt").read_text().strip()) / "night.py"
    relay_script = RELAY / "tp4-deepspec/relay.py"
    action = ["--orthrus-rev", SHA1, "--steps", "200,500"]
    if supervisor(PID, relay_script, action):
        stop(PID)
    print("SHA_1 接力已停止或已退出")
    if supervisor(old_pid, old_script, ["run"]):
        stop(old_pid)
    roots = [OLD]
    for step in (200, 500):
        root = RESULTS / f"eval-step{step}-v2-20261228"
        if (root / "manifest.json").is_file() and read(root / "manifest.json")["orthrus"] == SHA1:
            roots.append(root)
    for pid in list(units(roots)):
        stop(pid)
    require(not list(units(roots)), "Old unit still active")
    print("旧评测进程已停止或已退出")
    lock = RESULTS / "eval-newtpf-20261226"
    with (lock / ".night.lock").open("rb") as n, (lock / ".campaign.lock").open("rb") as c:
        for handle in (n, c):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stop_containers(roots)
        print("旧任务标签容器已清理")
        idle()


if __name__ == "__main__":
    main()
