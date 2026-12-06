"""Warm the exact TP2 programs without opening any Ascend device."""

from pathlib import Path
import subprocess
import sys

base = Path("/data/disk1/wangzili")
sys.path.insert(0, str(base / "orthrus-qwen38-pypto-20261105"))
from host_runtime import PYTHON, environment

env = environment()
cann = Path(env["ASCEND_HOME_PATH"])
if not cann.is_dir():
    fallback = "/usr/local/Ascend/ascend-toolkit/latest"
    env = {key: value.replace(str(cann), fallback) if key in (
        "PATH", "LD_LIBRARY_PATH", "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_OPP_PATH",
    ) else value for key, value in env.items()}
compiler = Path.cwd().parent.parent / "jit-compiler"
if not (compiler / "ptoas").is_file():
    compiler = Path.cwd().parent.parent / "compiler"
if (compiler / "ptoas").is_file():
    env["PTOAS_ROOT"] = str(compiler)
env.update(
    TORCH_DEVICE_BACKEND_AUTOLOAD="0", PYPTO_CODEGEN_MAX_WORKERS="2",
    ASCEND_RT_VISIBLE_DEVICES="", TASK_DEVICE="0,1",
    PREFIX_CACHE="0", ASYNC_SCHEDULING="0", MAX_MODEL_LEN="1024", MAX_NUM_SEQS="8",
    MAX_NUM_BATCHED_TOKENS="256", LONG_PREFILL_TOKEN_THRESHOLD="128",
    PYPTO_CACHE="1", PYPTO_CACHE_DIR=str(Path.cwd().parent.parent / "fixed-k8-auto-verifier-1k" / "jit"),
    MODEL_ROOT=str(base / "orthrus-qwen38-pypto-20261105/inference-tuning-20261116/model-view"),
    ORTHRUS_HEAD=str(base / "qwen38-historical-head-retest-20261202/head"),
    ORTHRUS_ONLINE_LAYERS="0", ORTHRUS_COMPACT_VERIFY_CAPACITY="0", ORTHRUS_BLOCK_SIZE="8",
    SPECULATIVE_METHOD="orthrus", NUM_SPECULATIVE_TOKENS="7", ORTHRUS_VERIFY_ROWS="8",
    OMP_NUM_THREADS="4", PYTHONPATH=f"{Path.cwd()}/pypto-serving-qwen3.8-27B:{env['PYTHONPATH']}",
)
code = """
from pypto.runtime.distributed_runner import _assemble_chip_callables
from serving.distributed import ServingConfig
from serving.orthrus.runner import OrthrusRunner
from serving.runtime import TensorParallelRunner
runner = OrthrusRunner(ServingConfig.from_env())
programs = TensorParallelRunner.compile_programs(runner)
for program in programs:
    _assemble_chip_callables(program)
print('Compiled', len(programs), 'programs', flush=True)
"""
raise SystemExit(subprocess.run([str(PYTHON), "-u", "-c", code], env=env, timeout=1200).returncode)
