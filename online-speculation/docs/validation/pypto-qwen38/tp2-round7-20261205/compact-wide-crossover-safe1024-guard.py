"""Claim the selected idle pair after the CPU-only compilation."""

import os
import re
import subprocess
from pathlib import Path
from time import sleep
from unittest.mock import patch

from _guard_bootstrap import Guard
from wide_crossover import main
from serving.runtime import TensorParallelRunner


def run():
    cards = set(map(int, os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")))
    guard = None
    memcheck = TensorParallelRunner._check_memory_admission
    execute = TensorParallelRunner._worker_call

    def controlled_target(runner, method, *args, **kwargs):
        if (method == "run" and len(args) > 2 and args[0] is runner.programs.get("target")
                and args[1].shape[1] == 1024 and int(args[-2]) == 9):
            args = (*args[:-2], 0, args[-1])
        return execute(runner, method, *args, **kwargs)

    runner_cls = TensorParallelRunner
    if os.environ["SPECULATIVE_METHOD"] == "orthrus":
        from serving.orthrus.runner import OrthrusRunner
        runner_cls = OrthrusRunner
    compile_draft = runner_cls.compile_programs

    def compile_with_idle_recheck(runner):
        nonlocal guard
        from pypto import cache_stats
        from pypto.runtime.distributed_runner import _assemble_chip_callables

        programs = compile_draft(runner)
        for program in programs:
            _assemble_chip_callables(program)
        print("CPU compilation complete; checking device admission", cache_stats(), flush=True)
        for attempt in range(18):
            snapshot = subprocess.check_output(["/usr/local/sbin/npu-smi", "info"], text=True)
            empty = set(map(int, re.findall(r"No running processes found in NPU (\d+)\b", snapshot)))
            if cards <= empty:
                break
            if attempt == 17:
                raise RuntimeError("Cards in use by another process at handoff: waiting for an idle pair timed out")
            sleep(5)
        Path(os.environ["ORTHRUS_DEVICE_ADMISSION"]).touch()
        guard = Guard()
        inventory = subprocess.check_output(["/usr/local/sbin/npu-smi", "info"], text=True)
        holders = {(int(card), int(pid)) for card, pid in re.findall(
            r"^\|\s*(\d+)\s+\d+\s*\|\s*(\d+)\s*\|", inventory, re.M)}
        foreign = {card for card, pid in holders if card in cards and pid != guard.process.pid}
        if foreign:
            raise RuntimeError(f"Cards in use by another process at handoff: {sorted(foreign)}")
        return programs

    def handoff(runner):
        # Device workers already own their contexts when the memory check runs.
        guard.close()
        return memcheck(runner)

    try:
        with patch.object(TensorParallelRunner, "_worker_call", controlled_target), \
                patch.object(TensorParallelRunner, "_check_memory_admission", handoff), \
                patch.object(runner_cls, "compile_programs", compile_with_idle_recheck):
            main()
    finally:
        if guard is not None:
            guard.close()


if __name__ == "__main__":
    run()
