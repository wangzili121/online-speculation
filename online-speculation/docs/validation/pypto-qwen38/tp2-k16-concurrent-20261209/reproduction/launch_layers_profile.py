"""Build or run the TP2-local draft MLP gate/up benchmark."""

import os
from shlex import join
from pathlib import Path
import subprocess
import sys


def main():
    base = Path("/data/disk1/wangzili")
    sys.path[:0] = [str(base / "orthrus-qwen38-pypto-20261105"),
                    str(base / "qwen38-orthrus-compact-training-round5-20261201"),
                    str(base / "qwen38-verifier-parity-20261201/online-speculation/scripts")]
    from host_runtime import PYTHON, environment
    from watch_glm53_validation import acquire_devices, idle_devices, release_devices

    def idle():
        return set(idle_devices(subprocess.check_output(["/usr/local/sbin/npu-smi", "info"], text=True)))

    compile_only = sys.argv[1:] == ["compile"]
    cards = () if compile_only else tuple(map(int, sys.argv[1:2]))
    locks = None
    if not compile_only:
        assert len(set(cards)) == 1, cards
        if not set(cards) <= idle():
            return 75
        locks = acquire_devices(base / "orthrus-glm53-flash-20261101", cards)
        if locks is None:
            return 75
    try:
        if not compile_only and not set(cards) <= idle():
            return 75
        env = environment()
        cann = Path(env["ASCEND_HOME_PATH"])
        if not cann.is_dir():
            fallback = Path("/usr/local/Ascend/ascend-toolkit/latest")
            assert fallback.is_dir()
            env = {key: value.replace(str(cann), str(fallback)) if key in (
                "PATH", "LD_LIBRARY_PATH", "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_OPP_PATH",
            ) else value for key, value in env.items()}
        compiler = Path.cwd().parent / "compiler"
        if (compiler / "ptoas").is_file():
            env["PTOAS_ROOT"] = str(compiler)
        env.update(
            ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, cards)), TASK_DEVICE="0",
            PREFIX_CACHE="0", ASYNC_SCHEDULING="0", MAX_MODEL_LEN="512", MAX_NUM_SEQS="2",
            MAX_NUM_BATCHED_TOKENS="128", LONG_PREFILL_TOKEN_THRESHOLD="128",
            PYPTO_CACHE="1", PYPTO_CACHE_DIR=str(Path.cwd() / "jit"),
            MODEL_ROOT="", OMP_NUM_THREADS="4",
            PYTHONPATH=f"{Path.cwd()}/pypto-serving-qwen3.8-27B:{Path.cwd()}/online-speculation/src:{env['PYTHONPATH']}",
        )
        env.update(PYPTO_RUNTIME_LOG="warn", COMPILE_ONLY=str(int(compile_only)),
                   BENCH_MSPROF=os.environ.get("BENCH_MSPROF", "0"),
                   BENCH_SWIMLANE=os.environ.get("BENCH_SWIMLANE", "0"))
        command = [str(PYTHON), "-u", "measure_layers_profile.py"]
        if os.environ.get("BENCH_MSPROF") == "1":
            profiler = Path(env["ASCEND_HOME_PATH"]) / "bin" / "msprof"
            if not profiler.is_file():
                profiler = Path("/usr/local/Ascend/ascend-toolkit/latest/bin/msprof")
            command = [str(profiler), f"--application={join(command)}",
                       f"--output={Path.cwd() / 'msprof-k16'}", "--aic-metrics=PipeUtilization",
                       "--runtime-api=on", "--ai-core=on"]
            logfile = "layers-msprof.log"
        else:
            logfile = "layers-compile.log" if compile_only else "layers-swimlane.log"
        with Path(logfile).open("w") as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    check=False, timeout=600)
        return result.returncode
    finally:
        if locks is not None:
            release_devices(locks)


if __name__ == "__main__":
    raise SystemExit(main())
