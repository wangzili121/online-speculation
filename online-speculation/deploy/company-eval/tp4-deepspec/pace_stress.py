"""Standalone parity probe, executed instead of uvicorn in an isolated trial."""
import asyncio
import json
import os
from pathlib import Path
import time

from serving.api import app, lifespan


def require(value, label):
    if not value:
        raise ValueError(label)


def check(engine):
    scheduler = engine.scheduler
    runner = engine.runner
    context = int(os.environ["PYPTO_CONTEXT"])
    short = context == 4096
    lengths = [1408] * 4 if short else [87040] * 3
    limit = 1024 if short else 1536
    restored = set()
    preempted = set()
    previous_restore = runner._restore_external
    previous_pause = runner.preempt

    def pause(req):
        previous_pause(req)
        preempted.add(req.request_id)

    def restore(req, slot, staged):
        result = previous_restore(req, slot, staged)
        if result and req.request_id in preempted:
            restored.add(req.request_id)
        return result

    runner.preempt = pause
    runner._restore_external = restore
    deadline = time.monotonic() + 1800

    def wait(jobs):
        while not all(job.terminal_sent for job in jobs):
            require(not scheduler.error and time.monotonic() < deadline, "trial timeout")
            time.sleep(0.05)
        require(all(len(job.generated) == limit and job.finish_reason == "length" for job in jobs),
                "trial failed or truncated")
        while scheduler.counts()["active"] or scheduler.counts()["queued"]:
            require(time.monotonic() < deadline, "trial drain timeout")
            time.sleep(0.05)

    def run(serial):
        jobs = []
        for i, length in enumerate(lengths):
            prompt = [1000 + i] + [1000 + (k % 97) for k in range(length - 1)]
            job = engine.submit_tokens(prompt, limit, ignore_eos=True, cache_namespace=f"trial-{serial}-{i}")
            jobs.append(job)
            if serial:
                wait([job])
        wait(jobs)
        return [list(job.generated) for job in jobs]

    reference = run(True)
    actual = run(False)
    require(actual == reference, "token mismatch")
    snap = engine.snapshot()
    kv = snap["tp4"]["cache"]["connector"]
    require(not snap["requests"]["errors"] and not snap["requests"]["cancelled"], "trial errors")
    require(not kv["cpu_store_errors"] and not kv["cpu_load_errors"], "host KV errors")
    require(preempted and restored and kv["cpu_stores"] and kv["cpu_loads"], "no actual preemption/restore")
    return dict(context=context, tokens=sum(map(len, actual)), diff=0, restored=len(restored),
                preemptions=len(preempted), stores=kv["cpu_stores"], loads=kv["cpu_loads"])


async def main():
    async with lifespan(app):
        result = await asyncio.to_thread(check, app.state.engine)
    Path("/case/trial.json").write_text(json.dumps(result))


if __name__ == "__main__":
    asyncio.run(main())
