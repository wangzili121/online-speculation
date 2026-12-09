"""Exercise the K16 serving policy with one resident model and head."""
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import socket
from threading import Thread
from time import monotonic, sleep
from types import MethodType

import uvicorn

from benchmark import fetch, stream
from serving import api
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
from serving.runtime import TensorParallelRunner
import width_sources


def main():
    config = ServingConfig.from_env()
    assert config.fixed_k16_solo and config.orthrus_verify_rows == 16
    assert config.orthrus_k16_verify_policy == "one_pass"
    engine = InferenceEngine(config)
    runner = engine.runner
    if os.getenv("BENCH_COMPILE_ONLY") == "1":
        print(f"Compiled {len(runner.compile_programs())} programs", flush=True)
        return
    api.InferenceEngine = lambda _: engine
    solve = runner._run_batch
    ar = MethodType(TensorParallelRunner._run_batch, runner)
    execute, propose = runner._execute, runner._propose
    width_sources.DATASETS = ("mbpp", "humaneval")
    prompts = width_sources.local_prompts(engine, Path(os.environ["BENCH_DATA"]), 2, output_budget=128)
    output = Path(os.environ["BENCH_OUTPUT"])
    report = dict(complete=False, context=config.max_model_len, cards=os.environ["BENCH_PHYSICAL_CARDS"],
                  source=os.environ["BENCH_SOURCE"], rows=[])

    def save():
        path = output / "report.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(report, separators=(",", ":")) + "\n")
        temp.replace(path)

    def idle():
        deadline = monotonic() + 30
        while runner.requests or engine.scheduler.active:
            if monotonic() > deadline:
                raise TimeoutError("Benchmark request failed to retire")
            sleep(.01)

    def run(mode, dataset, prompt, cap, *, temperature=0, replay=None, keep=None):
        idle()
        runner.settings = replace(config, orthrus_k16_verify_policy=mode) if mode == "adaptive" else config
        runner._run_batch = ar if mode == "ar" else solve
        engine.scheduler.speculative_tokens = 0 if mode == "ar" else 15
        calls = Counter()
        prior = runner.spec_stats.copy()

        def target(kind, slots, chunks, *args, **kwargs):
            if kwargs.get("snapshot_mode"):
                calls[len(chunks[0])] += 1
            return execute(kind, slots, chunks, *args, **kwargs)

        def draft(batch, **kwargs):
            normal = propose(batch, **kwargs)
            if replay is None:
                return normal
            ((slot, count),), ((tokens, law),) = batch, normal
            assert law is None
            start = slot.generated_count
            accepted = min(count, keep)
            candidates = replay[start:start + accepted]
            if accepted < count:
                bad = 0 if replay[start + accepted] != 0 else 1
                candidates = candidates + [bad] + tokens[accepted + 1:]
            return [(candidates, None)]

        runner._execute, runner._propose = target, draft
        row = stream(url, prompt, cap, temperature=temperature, ignore_eos=True)
        idle()
        stats = {key: runner.spec_stats[key] - value for key, value in prior.items()}
        return dict(mode=mode, dataset=dataset, temperature=temperature, replay_keep=keep,
                    calls=dict(calls), stats=stats, **row)

    def store(row, reference):
        row["exact"] = row["tokens"] == reference
        report["rows"].append(row)
        save()
        print(row["dataset"], row["usage"], row["mode"], row["temperature"], row["replay_keep"],
              row["exact"], row["stats"]["rounds"], row["calls"], flush=True)
        assert row["exact"], row["dataset"]

    server = uvicorn.Server(uvicorn.Config(api.app, log_level="warning", access_log=False))
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    thread = Thread(target=server.run, kwargs={"sockets": [sock]})
    save()
    Path(os.environ["ORTHRUS_DEVICE_ADMISSION"]).touch()
    thread.start()
    try:
        deadline = monotonic() + 1200
        while not server.started and thread.is_alive() and monotonic() < deadline:
            sleep(.2)
        assert server.started
        fetch(url, "/health")
        seeds = [prompt for prompts_in_dataset in prompts.values() for prompt in prompts_in_dataset]
        run("adaptive", "warmup", seeds[0], 24)
        run("one_pass", "warmup", seeds[0], 24)
        for dataset, entries in prompts.items():
            for i, prompt in enumerate(entries):
                reference = run("ar", dataset, prompt, 96)
                store(reference, reference["tokens"])
                policies = ("adaptive", "one_pass")
                for mode in policies if i % 2 == 0 else policies[::-1]:
                    row = run(mode, dataset, prompt, 96)
                    store(row, reference["tokens"])
                    if mode == "one_pass":
                        assert row["stats"]["verify_calls"] == row["stats"]["rounds"]

        prefix = [token for prompt in seeds for token in prompt]
        prompt = (prefix * (3400 // len(prefix) + 1))[:3400]
        for name, prompt in (("short", seeds[0]), ("long", prompt)):
            reference = run("ar", name, prompt, 37)
            store(reference, reference["tokens"])
            for keep in (0, 10):
                for mode in ("adaptive", "one_pass"):
                    row = run(mode, name, prompt, 37, replay=reference["tokens"], keep=keep)
                    store(row, reference["tokens"])
                    if mode == "one_pass":
                        assert row["stats"]["verify_calls"] == row["stats"]["rounds"]
            sampled = run("adaptive", name, prompt, 16, temperature=1)
            store(sampled, sampled["tokens"])
            one_pass = run("one_pass", name, prompt, 16, temperature=1)
            store(one_pass, sampled["tokens"])
            assert one_pass["calls"] == sampled["calls"]
        report["complete"] = True
        save()
    finally:
        server.should_exit = True
        thread.join(timeout=30)


if __name__ == "__main__":
    main()
