"""Hold the same idle pair while evaluating the three native serving modes."""

import fcntl
import json
import os
import re
import signal
import socket
from pathlib import Path
import subprocess
import sys
from time import monotonic, time_ns


def descendants(pid):
    children = {}
    processes = subprocess.check_output(["ps", "-e", "-o", "pid=,ppid="], text=True)
    for line in processes.splitlines():
        child, parent = map(int, line.split())
        children.setdefault(parent, []).append(child)
    family = [pid]
    for member in family:
        family.extend(children.get(member, ()))
    return family


def stop_owned_phase(process):
    # PyPTO chip workers can create their own process groups. Follow ancestry.
    family = descendants(process.pid)
    for pid in reversed(family):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        return process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        for pid in reversed(descendants(process.pid)):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        return process.wait()


def run_phase(command, settings, log, cards):
    """Exclude mixed-tenant timings, including jobs that start after admission."""
    with subprocess.Popen(command, env=settings, stdout=log, stderr=subprocess.STDOUT,
                          start_new_session=True) as process:
        deadline = monotonic() + 2100
        while monotonic() < deadline:
            try:
                return process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                pass
            gate = Path(settings['ORTHRUS_DEVICE_ADMISSION'])
            if not gate.exists():
                continue
            inventory = subprocess.check_output(
                ["/usr/local/sbin/npu-smi", "info"], text=True, timeout=10
            )
            family = set(descendants(process.pid))
            for card, pid in re.findall(r"^\|\s*(\d+)\s+\d+\s*\|\s*(\d+)\s*\|", inventory, re.M):
                if int(card) not in cards:
                    continue
                try:
                    os.kill(int(pid), 0)
                except ProcessLookupError:
                    continue
                except PermissionError:
                    pass
                if int(pid) not in family:
                    if pid in descendants(process.pid):
                        continue
                    identity = subprocess.run(["ps", "-p", str(pid), "-o", "user=,ppid=,comm="],
                                              text=True, capture_output=True, check=False).stdout.strip()
                    if not identity:
                        continue
                    log.write(f"Cards in use by another process at handoff: [{card}], pid {pid}, {identity}\n")
                    log.flush()
                    return stop_owned_phase(process)
        stop_owned_phase(process)
        raise TimeoutError("Model phase exceeded the allotted 2100 seconds")


def main():
    with Path(".benchmark.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 75
        return measure()


def measure():
    base = Path("/data/disk1/wangzili")
    sys.path[:0] = [str(base / "orthrus-qwen38-pypto-20261105"),
                    str(base / "qwen38-orthrus-compact-training-round5-20261201"),
                    str(base / "qwen38-verifier-parity-20261201/online-speculation/scripts")]
    from host_runtime import PYTHON, environment
    from watch_glm53_validation import acquire_devices, idle_devices, release_devices

    def idle():
        return set(idle_devices(subprocess.check_output(["/usr/local/sbin/npu-smi", "info"], text=True)))

    cards = tuple(map(int, sys.argv[1:3]))
    if len(set(cards)) != 2 or not set(cards) <= idle():
        return 75
    locks = acquire_devices(base / "orthrus-glm53-flash-20261101", cards)
    if locks is None:
        return 75
    try:
        env = environment()
        cann = Path(env["ASCEND_HOME_PATH"])
        if not cann.is_dir():
            fallback = Path("/usr/local/Ascend/ascend-toolkit/latest")
            assert fallback.is_dir()
            env = {key: value.replace(str(cann), str(fallback)) if key in (
                "PATH", "LD_LIBRARY_PATH", "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_OPP_PATH",
            ) else value for key, value in env.items()}
        compiler = Path.cwd().parent.parent / "jit-compiler"
        if not (compiler / "ptoas").is_file():
            compiler = Path.cwd().parent.parent / "compiler"
        if (compiler / "ptoas").is_file():
            env["PTOAS_ROOT"] = str(compiler)
        env.update(
            TORCH_DEVICE_BACKEND_AUTOLOAD="0", PYPTO_CODEGEN_MAX_WORKERS="4",
            ORTHRUS_COMPACT_VERIFY_CAPACITY="0",
            TRACE_32=os.environ.get("TRACE_32", "0"),
            FORCE_GENERAL_32=os.environ.get("FORCE_GENERAL_32", "0"),
            FORCE_EXTERNAL_32=os.environ.get("FORCE_EXTERNAL_32", "0"),
            FORCE_MICROBATCH_32=os.environ.get("FORCE_MICROBATCH_32", "0"),
            FIRST_RESTORE_32=os.environ.get("FIRST_RESTORE_32", "0"),
            BOUNDARY_32=os.environ.get("BOUNDARY_32", "0"),
            PYPTO_PERSISTENT_L3_DOMAINS=os.environ.get("PYPTO_PERSISTENT_L3_DOMAINS", "1"),
            ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, cards)), TASK_DEVICE="0,1",
            BENCHMARK_NODE=socket.gethostname(), PYPTO_RUNTIME_LOG="warn", ORTHRUS_ONLINE_LAYERS="0",
            PREFIX_CACHE="0", ASYNC_SCHEDULING="1", MAX_MODEL_LEN="2048", MAX_NUM_SEQS="1",
            MAX_NUM_BATCHED_TOKENS="1024", LONG_PREFILL_TOKEN_THRESHOLD="0",
            PYPTO_CACHE="1", PYPTO_CACHE_DIR=str(Path.cwd().parent / "fixed-k8-auto-verifier-1k" / "jit"),
            MODEL_ROOT=str(Path(sys.argv[3])), OMP_NUM_THREADS="4",
            PYTHONPATH=f"{Path.cwd()}/pypto-serving-qwen3.8-27B:{env['PYTHONPATH']}",
        )
        head = Path(sys.argv[4])
        assert head.is_dir() and Path(env["MODEL_ROOT"]).is_dir()
        for mode in os.environ.get("COMPARE_MODES", "ar,control,optimized,mtp3").split(","):
            warm = "warm"
            path = Path(f"{mode}-http.json")
            if path.is_file():
                report = json.loads(path.read_text())
                if report.get("complete"):
                    assert report["identity"]["cards"] == env["ASCEND_RT_VISIBLE_DEVICES"]
                    continue
            if not set(cards) <= idle():
                return 75
            native = mode in ("ar", "mtp3")
            checkout = "native" if native else ("score" if mode == "paired-score" else ".")
            source = (Path.cwd() / checkout / "pypto-serving-qwen3.8-27B").resolve()
            assert (source / "serving/runtime.py").is_file()
            if native:
                # The native checkout predates the Python 3.10 SSE poll fix.
                api = source / "serving/api.py"
                contents = api.read_text()
                old = "except TimeoutError:\n            continue"
                new = "except asyncio.TimeoutError:\n            continue"
                if old in contents:
                    api.write_text(contents.replace(old, new, 1))
            settings = dict(
                env, WARM_DRAFTS="1" if warm == "warm" else "0",
                ORTHRUS_DEVICE_ADMISSION=str(Path.cwd() / f".admission-{time_ns()}"),
                SPECULATIVE_METHOD="qwen3_5_mtp" if native else "orthrus",
                NUM_SPECULATIVE_TOKENS={"ar":"0", "mtp3":"3"}.get(mode, "7"),
                ORTHRUS_BLOCK_SIZE="" if native else "8",
                ORTHRUS_HEAD="" if native else str(head),
                ORTHRUS_VERIFY_ROWS="4" if native else "8",
                MAX_NUM_SEQS="1",
                PYTHONPATH=f"{source}:{env['PYTHONPATH']}",
            )
            with Path(f"{mode}-http.log").open("w") as log:
                command = [str(PYTHON), "-u", "probe_guard.py", mode]
                status = run_phase(command, settings, log, cards)
            if status:
                logfile = Path(f"{mode}-http.log")
                if "Cards in use by another process at handoff" in logfile.read_text():
                    logfile.rename(f"{mode}-contention-{time_ns()}.log")
                    return 75
                raise subprocess.CalledProcessError(status, command)
    finally:
        release_devices(locks)


if __name__ == "__main__":
    raise SystemExit(main())
