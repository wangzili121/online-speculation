"""Inspect or stop the two known C64 campaigns without changing their files."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess as sp
import sys
import time

W = Path("/workspace/models/wangzili/orthrus-eval-work")
PACE = W / "pace-c64-bff43ef"
OLD = W / "results/eval-step200-v3-c64"
ARTICLE = W / "article50-node8-RJyVM3/replay-c64-8e516b69-step200"
LEGACY = W / "c64-1fe00f3/tp4-deepspec/c64.py"
SSH = ["ssh", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "root@7.150.0.37"]
HOST = socket.gethostname().split(".")[0]
CASES = {"node7": ("w1-node7-mtp3", "w2-node7-orthrus"),
         "node8": ("w1-node8-orthrus", "w2-node8-mtp3")}


def out(*args):
    return sp.check_output(args, text=True, timeout=25).strip()


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def labels():
    allowed = {"qwen38.deepspec.run=" + str(PACE / case) for case in CASES[HOST]}
    if HOST == "node7":
        allowed.update("newtpf.overnight=" + str(OLD / stage / group)
                       for stage in ("agentx", "static") for group in ("0123", "4567"))
    else:
        allowed.update("qwen38.deepspec.run=" + str(ARTICLE / "C64" / arm / "4567")
                       for arm in ("mtp3", "orthrus"))
    return sorted(allowed)


def containers():
    ids = set()
    for label in labels():
        ids.update(out("docker", "ps", "-q", "--no-trunc", "--filter", "label=" + label).split())
    return ids


def workers():
    targets = {PACE / "pace_pair.py": {"resume", "wave", "run"},
               LEGACY: {"overnight", "static", "agentx"} if HOST == "node7" else {"article"}}
    procs = {}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            argv = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
            if not Path(argv[0]).name.startswith("python"):
                continue
            i = 1
            while i < len(argv) and argv[i] in ("-B", "-u", "-Bu", "-uB"):
                i += 1
            if i + 1 >= len(argv) or Path(argv[i]).name not in ("pace_pair.py", "c64.py"):
                continue
            path = (proc / "cwd" / argv[i]).resolve()
            if argv[i+1] in targets.get(path, set()):
                procs[int(proc.name)] = argv[i+1]
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return procs


def status():
    for name in CASES[HOST]:
        case = PACE / name
        try:
            s = read(case / "summary.json")
            before = read(case / "metrics-before.txt")
        except json.JSONDecodeError:
            print(name, "结果写入中")
            continue
        if s:
            result = f"已汇总 窗口/整轮 {s['window']}/{s['overall']} tok/s"
        elif (case / "metrics-after.txt").exists():
            result = "已结束待汇总"
        elif before:
            elapsed = max(0, int((time.time_ns() - before["_agentx_capture"]["boundary_ns"]) / 1e9))
            result = f"已计时 {min(3600,elapsed)}/3600s"
        elif (case / "client.log").exists():
            result = "客户端已启动，未计时"
        else:
            result = "起服或预热" if case.exists() else "未启动"
        print(name, result)
    if HOST == "node7":
        pairs = list((OLD / "static/paired").glob("*.json"))
        print("原版C64 静态", len(pairs), "/15 AgentX",
              read(OLD / "agentx/complete.json").get("status", "未汇总"))
    else:
        summary = read(ARTICLE / "summary.json")
        print("原版C64 摘要", next((v["status"] for v in summary if v["job"] == "C64"), "未汇总"))
    print(HOST, "评测进程", len(workers()), "容器", len(containers()), flush=True)


def terminate(roles):
    for pid, role in workers().items():
        if role in roles and workers().get(pid) == role:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def stop():
    terminate({"resume", "wave", "overnight"})
    terminate({"run", "agentx", "static", "article"})
    ids = containers()
    if ids:
        sp.run(["docker", "stop", "-t", "45", *sorted(ids)], timeout=100,
               stdout=sp.DEVNULL, stderr=sp.DEVNULL)
    deadline = time.monotonic() + 60
    while True:
        live, left = workers(), containers()
        info = out("npu-smi", "info")
        idle = len(set(re.findall(r"No running processes found in NPU ([0-7])\b", info)))
        if (not live and not left and idle == 8) or time.monotonic() >= deadline:
            print(HOST, "剩余评测进程", len(live), "容器", len(left), "空闲NPU", f"{idle}/8", flush=True)
            return not live and not left and idle == 8
        time.sleep(2)


def run_remote(action):
    return sp.run([*SSH, "python3", "-B", "-", action, "--remote"],
                  input=Path(__file__).read_text(), text=True).returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["status", "stop"])
    parser.add_argument("--remote", action="store_true")
    args = parser.parse_args()
    if HOST != ("node8" if args.remote else "node7"):
        raise ValueError("unexpected hostname")
    if args.remote:
        if args.action == "status":
            status()
            return 0
        return int(not stop())
    status()
    remote_status = run_remote("status")
    if args.action == "status":
        return remote_status
    if remote_status:
        raise RuntimeError("node8 inspection failed")
    # Ensure the coordinator cannot start a new remote worker during shutdown.
    terminate({"resume", "wave", "overnight"})
    try:
        remote_stop = run_remote("stop")
    finally:
        local_ok = stop()
    return int(bool(remote_stop) or not local_ok)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, sp.SubprocessError) as exc:
        print(HOST, type(exc).__name__, str(exc)[:120], file=sys.stderr)
        sys.exit(1)
