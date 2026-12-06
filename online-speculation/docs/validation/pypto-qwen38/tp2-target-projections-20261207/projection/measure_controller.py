"""Compile offline, then briefly use one idle device for the resident kernel comparison."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

BASE = Path("/data/disk1/wangzili")
sys.path[:0] = [str(BASE / "orthrus-qwen38-pypto-20261105"),
                str(BASE / "qwen38-verifier-parity-20261201/online-speculation/scripts")]
from host_runtime import PYTHON, environment
from watch_glm53_validation import acquire_devices, idle_devices, release_devices
from launch import run_phase


def idle():
    return set(idle_devices(subprocess.check_output(["/usr/local/sbin/npu-smi", "info"], text=True)))


def main():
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
    admission = Path.cwd() / ".kernel-admission"
    env.update(ASCEND_RT_VISIBLE_DEVICES="", TASK_DEVICE="0", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
               PYPTO_CACHE="1", PYPTO_CACHE_DIR=str(Path.cwd() / "jit"), PYPTO_CODEGEN_MAX_WORKERS="4",
               ORTHRUS_DEVICE_ADMISSION=str(admission),
               OMP_NUM_THREADS="2", PYTHONPATH=f"{Path.cwd().parent / 'pack-ordinary-target' / 'pypto-serving-qwen3.8-27B'}:{env['PYTHONPATH']}")
    command = [str(PYTHON), "-u", "measure.py"]
    with Path("measure-compile.log").open("w") as log:
        subprocess.run([*command, "--compile-only"], env=env, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=900)
    deadline = monotonic() + 1800
    allowed = {int(os.environ["ORTHRUS_KERNEL_CARD"])} if "ORTHRUS_KERNEL_CARD" in os.environ else {5}
    while monotonic() < deadline:
        for device in sorted(idle() & allowed):
            locks = acquire_devices(BASE / "orthrus-glm53-flash-20261101", [device])
            if locks is None:
                continue
            try:
                if device not in idle():
                    continue
                print("Resident kernel comparison on", device, flush=True)
                admission.touch()
                with Path("measure.log").open("w") as log:
                    status = run_phase(command, dict(env, ASCEND_RT_VISIBLE_DEVICES=str(device)), log, [device])
                if status and "Cards in use by another process" in Path("measure.log").read_text():
                    continue
                return status
            finally:
                admission.unlink(missing_ok=True)
                release_devices(locks)
        sleep(10)
    return 75


if __name__ == "__main__":
    with Path(".measure.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(main())
