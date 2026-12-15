"""Opt-in TP4 diagnosis only. Log host submissions without prompts or tensor data."""
import itertools
import os
from pathlib import Path
import runpy
import sys
import time


def install(runner, stream):
    submit = runner.DistributedWorker._submit_compiled
    chip = runner._submit_chip
    programs = itertools.count(1)
    counts = {}

    def trace_program(self, compiled, *args, **kwargs):
        print(time.monotonic_ns(), "program", next(programs), compiled.output_dir.name, file=stream)
        return submit(self, compiled, *args, **kwargs)

    def trace_chip(orch, callable_id, task_args, config, worker):
        caller = sys._getframe(1)
        names = caller.f_locals.get("callables", {})
        name = next((k for k, v in names.items() if v is callable_id), "?")
        counts[worker] = counts.get(worker, 0) + 1
        print(time.monotonic_ns(), "chip", worker, counts[worker], caller.f_code.co_name, name,
              file=stream)
        del caller
        return chip(orch, callable_id, task_args, config, worker)

    runner.DistributedWorker._submit_compiled = trace_program
    runner._submit_chip = trace_chip


if __name__ == "__main__":
    from pypto.runtime import distributed_runner

    path = Path("/work") / f"dispatch-{os.getpid()}.log"
    with path.open("x", buffering=1) as out:
        install(distributed_runner, out)
        runpy.run_module("uvicorn", run_name="__main__")
