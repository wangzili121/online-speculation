"""Same-device K16 HTTP width comparison, with serving traces on warm requests."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import socket
from threading import Barrier, Thread
from time import monotonic, monotonic_ns, sleep
from types import MethodType, SimpleNamespace
from unittest.mock import patch
from urllib.request import Request, urlopen

import uvicorn

from benchmark import fetch, stream
from serving import api
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
from serving.runtime import TensorParallelRunner
from serving.orthrus import runner as runner_module
from width_sources import local_prompts


def profile_request(url, action):
    with urlopen(Request(url + f"/{action}_profile", method="POST"), timeout=30) as response:
        return json.load(response)


def main():
    config = ServingConfig.from_env()
    engine = InferenceEngine(config)
    runner = engine.runner
    reference_drafts, optimized_drafts = {}, {}
    compile_programs = runner.compile_programs
    make_draft_program = runner_module.make_draft_program

    def make_pair(**options):
        size = options["batch_size"]
        baseline = make_draft_program(**options)
        candidate = make_draft_program(**dict(options, reuse_streaming_scores=True, direct_attention_output=True))

        def compile_pair(*args, **kwargs):
            reference_drafts[size] = baseline.compile(*args, **kwargs)
            optimized_drafts[size] = candidate.compile(*args, **kwargs)
            return reference_drafts[size]

        return SimpleNamespace(compile=compile_pair)

    def compile_both():
        with patch.object(runner_module, "make_draft_program", make_pair):
            programs = compile_programs()
        return programs + list(optimized_drafts.values())

    runner.compile_programs = compile_both
    if os.getenv("BENCH_COMPILE_ONLY") == "1":
        print(f"Compiled {len(runner.compile_programs())} programs", flush=True)
        return
    api.InferenceEngine = lambda _: engine
    native = runner._run_batch
    ar = MethodType(TensorParallelRunner._run_batch, runner)
    prompts = local_prompts(engine, Path(os.environ["BENCH_DATA"]), 3, output_budget=128)
    seeds = [x for group in prompts.values() for x in group]
    prompt_pool = [token for p in seeds for token in p]
    prompt_pool *= (config.max_model_len // len(prompt_pool) + 2)
    output = Path(os.environ["BENCH_OUTPUT"])
    orthrus_rows = config.orthrus_verify_rows
    clean_arms = ((0, False), (8, False), (8, True))
    report = dict(complete=False, context=config.max_model_len, capacity=config.max_num_seqs,
                  physical_cards=os.environ["BENCH_PHYSICAL_CARDS"], source=os.environ["BENCH_SOURCE"],
                  rows=[], profiles=[], mismatches=[])

    def save():
        path = output / "report.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, separators=(",", ":")))
        tmp.replace(path)

    def idle():
        deadline = monotonic() + 20
        while runner.requests or engine.scheduler.active:
            if monotonic() >= deadline:
                raise RuntimeError("Request did not retire")
            sleep(.01)

    def inputs(count, length):
        selected = []
        for i in range(count):
            suffix = seeds[i % len(seeds)][-length:]
            start = i * 11
            selected.append(prompt_pool[start:start + length - len(suffix)] + suffix)
        return selected

    def measure(width, count, length, cap, *, compact=False):
        idle()
        runner._run_batch = native if width else ar
        runner._orthrus_k16_compact_top1 = False
        runner.draft_programs = optimized_drafts.copy() if compact else reference_drafts.copy()
        runner.settings = replace(config, orthrus_verify_rows=width or orthrus_rows)
        engine.scheduler.speculative_tokens = 15 if width else 0
        before = runner.spec_stats.copy()
        ready = Barrier(count)

        def run(prompt):
            ready.wait(timeout=10)
            return stream(url, prompt, cap, ignore_eos=True)

        start = monotonic_ns()
        with ThreadPoolExecutor(max_workers=count) as clients:
            responses = list(clients.map(run, inputs(count, length)))
        wall = monotonic_ns() - start
        idle()
        counters = {key: runner.spec_stats[key] - val for key, val in before.items()}
        return dict(verify_rows=width, optimized_attention=compact, requests=count, input_tokens=length, output_tokens=cap,
                    elapsed_ns=wall, stats=counters, responses=responses)

    server = uvicorn.Server(uvicorn.Config(api.app, log_level="warning", access_log=False))
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    thread = Thread(target=server.run, kwargs={"sockets":[sock]})
    save()
    Path(os.environ["ORTHRUS_DEVICE_ADMISSION"]).touch()
    thread.start()
    try:
        deadline = monotonic() + 1200
        while not server.started and thread.is_alive() and monotonic() < deadline:
            sleep(.2)
        assert server.started
        fetch(url, "/health")
        batch_sizes = tuple(sorted({1, min(2, config.max_num_seqs), config.max_num_seqs}))
        lengths = [128, 1900, 4096, 6144, 8000]
        for count in batch_sizes:
            for width, compact in clean_arms:
                measure(width, count, 128, 16, compact=compact)
            for j, length in enumerate(lengths):
                storage = {}
                for width, compact in clean_arms if j % 2 == 0 else clean_arms[::-1]:
                    row = measure(width, count, length, 64, compact=compact)
                    storage[width, compact] = [response["tokens"] for response in row["responses"]]
                    report["rows"].append(row)
                    save()
                    stats = row["stats"]
                    print("clean", count, length, width, compact, round(count * 64e9 / row["elapsed_ns"], 3),
                          stats["rounds"], stats["accepted"], stats["verify_calls"], flush=True)
                if any(value != storage[0, False] for value in storage.values()):
                    report["mismatches"].append([count, length])
                    save()
        for count in batch_sizes:
            for width, compact in clean_arms[1:]:
                for length in (1900, lengths[-1]):
                    started = profile_request(url, "start")
                    assert started["started"], started
                    try:
                        row = measure(width, count, length, 24, compact=compact)
                    finally:
                        stopped = profile_request(url, "stop")
                    assert stopped["stopped"] and stopped["events"], stopped
                    path = output / f"trace-c{count}-i{length}-v{width}-opt{int(compact)}.json"
                    Path(stopped["output"]).replace(path)
                    report["profiles"].append(dict(path=path.name, events=stopped["events"], counters=row["stats"]))
                    save()
        report["complete"] = True
        save()
    finally:
        server.should_exit = True
        thread.join(timeout=30)


if __name__ == "__main__":
    main()
