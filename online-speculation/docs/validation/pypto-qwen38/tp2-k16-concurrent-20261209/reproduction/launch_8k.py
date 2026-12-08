"""Compile the comparison first and use only an idle, guarded TP2 pair."""

import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep, time_ns

base = Path("/data/disk1/wangzili")
project = base / "qwen38-tp2-orthrus-20261202"
stage = Path(__file__).resolve().parent
sys.path[:0] = [
    str(stage.parent),
    str(base / "orthrus-qwen38-pypto-20261105"),
    str(base / "qwen38-verifier-parity-20261201/online-speculation/scripts"),
    str(base / "qwen38-orthrus-compact-training-round5-20261201"),
    str(project / "concurrent-orthrus/single-2k-fast-path"),
]
from host_runtime import PYTHON, environment
from launch_probe import run_phase
from watch_glm53_validation import acquire_devices, idle_devices, release_devices


def inventory():
    return set(idle_devices(subprocess.check_output(
        ["/usr/local/sbin/npu-smi", "info"], text=True, timeout=10)))


def main():
    node = sys.argv[1]
    assert node in ("61", "167", "111")
    if node == "61":
        head = base / "qwen38-historical-head-retest-20261202/head"
        dataset = base / "qwen38-packed-repro-20261204.F0W612"
        model = base / "qwen38-company-tp2-a7b1f54/model"
        candidates = ((0, 1), (2, 3), (4, 5), (6, 7))
    elif node == "111":
        head = base / "orthrus-qwen38-tp2-online-20261118/assets/step160-suffix-tp2"
        dataset = stage.parent / "data"
        candidates = ((6, 7), (4, 5), (1, 2))
        model = Path("/data/disk/models/Qwen3.8-27B")
    else:
        head = base / "orthrus-qwen38-pypto-opt-20261127/full64-gsm8k-final-tp2"
        dataset = base / "qwen38-dspark-preflight.FcsXXCEC/data"
        candidates = ((0, 1), (2, 3), (6, 7), (4, 5))
        model = Path("/data/disk/wangzili/models/Qwen3.8-27B")
    required_files = (
        model / "model.safetensors.index.json", model / ".cache/huggingface/download/config.json.metadata",
        head / "manifest.json", head / "rank0.safetensors", head / "rank1.safetensors",
        dataset / "deepspec-gsm8k.jsonl",
    )
    for required in required_files:
        assert required.is_file(), required

    env = environment()
    cann = Path(env["ASCEND_HOME_PATH"])
    if not cann.is_dir():
        fallback = Path("/usr/local/Ascend/ascend-toolkit/latest")
        assert fallback.is_dir()
        for key in ("PATH", "LD_LIBRARY_PATH", "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_OPP_PATH"):
            if key in env:
                env[key] = env[key].replace(str(cann), str(fallback))
    for compiler in (project / "jit-compiler", project / "compiler"):
        if (compiler / "ptoas").is_file():
            env["PTOAS_ROOT"] = str(compiler)
            break
    gate = stage / ".admitted"
    env.update(
        PYTHONPATH=f'{stage}/pypto-serving-qwen3.8-27B:{stage.parent}:{env["PYTHONPATH"]}',
        ORTHRUS_DEVICE_ADMISSION=str(gate), TASK_DEVICE="0,1",
        BENCH_SOURCE=os.environ.get("BENCH_SOURCE", "cf70230"), BENCH_DATA=str(dataset),
        BENCH_PER_DATASET="4", BENCH_Q16_GDN="0", MODEL_ROOT=str(model), ORTHRUS_HEAD=str(head),
        SPECULATIVE_METHOD="orthrus", ORTHRUS_BLOCK_SIZE="16", NUM_SPECULATIVE_TOKENS="15",
        ORTHRUS_VERIFY_ROWS=os.getenv("BENCH_VERIFY_ROWS", "8"), ORTHRUS_ONLINE_LAYERS="0", PREFIX_CACHE="0", ASYNC_SCHEDULING="0",
        MAX_MODEL_LEN=os.getenv("BENCH_CONTEXT", "8192"), MAX_NUM_SEQS=os.getenv("BENCH_CONCURRENCY", "2"), MAX_NUM_BATCHED_TOKENS="1024",
        LONG_PREFILL_TOKEN_THRESHOLD="128",
        PYPTO_CACHE="1", PYPTO_CACHE_DIR=str(project / "fixed-k8-auto-verifier-1k/jit"),
        PYPTO_RUNTIME_LOG="warn", PYPTO_PERSISTENT_L3_DOMAINS="1", PYPTO_CODEGEN_MAX_WORKERS="4",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        OMP_NUM_THREADS="4",
    )
    command = [str(PYTHON), "-u", str(stage / "bench_attention_service.py")]
    preflight = dict(env, BENCH_COMPILE_ONLY="1", ASCEND_RT_VISIBLE_DEVICES="")
    if os.getenv("BENCH_SKIP_COMPILE") != "1":
        with (stage / "compile.log").open("w") as log:
            compile_status = subprocess.run(command, env=preflight, stdout=log, stderr=subprocess.STDOUT,
                                            timeout=1200, check=False).returncode
        print("A2 compilation", compile_status, socket.gethostname(), flush=True)
        if compile_status or os.getenv("BENCH_COMPILE_ONLY") == "1":
            return compile_status

    deadline = monotonic() + 900
    while monotonic() < deadline:
        free = inventory()
        for pair in candidates:
            if not set(pair) <= free:
                continue
            locks = acquire_devices(base / "orthrus-glm53-flash-20261101", pair)
            if locks is None:
                continue
            try:
                if not set(pair) <= inventory():
                    continue
                pair_text = ",".join(map(str, pair))
                out = stage / f"run-{time_ns()}"
                out.mkdir()
                gate.unlink(missing_ok=True)
                settings = dict(env, ASCEND_RT_VISIBLE_DEVICES=pair_text, BENCH_PHYSICAL_CARDS=pair_text,
                                BENCH_OUTPUT=str(out), SA_PROFILE_OUTPUT=str(out / "traces"), SA_PROFILE_LEVEL="e2e,kernel")
                print("Idle TP2 pair admitted", pair, out, flush=True)
                with (out / "model.log").open("w") as log:
                    status = run_phase(command, settings, log, pair)
                print("Paired comparison", pair, status, flush=True)
                if status == 0:
                    (stage / "completed_run").write_text(str(out) + "\n")
                    return 0
                failure = (out / "model.log").read_text()
                if "Cards in use by another process at handoff" not in failure and "507899" not in failure:
                    return status
                sleep(12)
            finally:
                gate.unlink(missing_ok=True)
                release_devices(locks)
        sleep(8)
    return 75


if __name__ == "__main__":
    raise SystemExit(main())
