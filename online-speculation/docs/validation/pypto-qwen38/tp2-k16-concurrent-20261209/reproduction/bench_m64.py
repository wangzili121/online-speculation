"""Same-device K16 HTTP width comparison, with serving traces on warm requests."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import socket
from threading import Barrier, Thread
from time import monotonic, monotonic_ns, sleep
from types import MethodType
from urllib.request import Request, urlopen

import uvicorn

from benchmark import fetch, stream
from serving import api
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
from serving.runtime import TensorParallelRunner
from width_sources import local_prompts


def profile_request(url, action):
    with urlopen(Request(url + f"/{action}_profile", method="POST"), timeout=30) as response:
        return json.load(response)


def main():
    config = ServingConfig.from_env()
    engine = InferenceEngine(config)
    runner = engine.runner
    if os.getenv("BENCH_COMPILE_ONLY") == "1":
        print(f"Compiled {len(runner.compile_programs())} programs", flush=True)
        return
    api.InferenceEngine = lambda _: engine
    native = runner._run_batch
    propose = runner._propose
    checks = []
    audit_proposals = False
    ar = MethodType(TensorParallelRunner._run_batch, runner)
    prompts = local_prompts(engine, Path(os.environ["BENCH_DATA"]), 3, output_budget=128)
    seeds = [x for group in prompts.values() for x in group]
    prompt_pool = [token for p in seeds for token in p]
    prompt_pool *= (config.max_model_len // len(prompt_pool) + 2)
    output = Path(os.environ["BENCH_OUTPUT"])
    orthrus_rows = config.orthrus_verify_rows
    arms = (0, 4, 8) if orthrus_rows == 8 else (0, 4)
    compare_top1 = os.getenv("BENCH_COMPARE_TOP1") == "1"
    clean_arms = [(width, False) for width in arms]
    if compare_top1:
        clean_arms.append((8, True))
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

    def oracle_replay(prompts, oracle, keep_count):
        outputs = {tuple(p): r for p, r in zip(prompts, oracle, strict=True)}

        def replay(batch, **options):
            actual = propose(batch, **options)
            result = []
            for (slot, count), (tokens, _) in zip(batch, actual, strict=True):
                remaining = outputs[tuple(slot.request.prompt_ids)][slot.generated_count:]
                keep = min(count, keep_count, len(remaining))
                draft = remaining[:keep]
                if keep < count and keep < len(remaining):
                    draft += [(remaining[keep] + 1) % 248320] + tokens[keep + 1:]
                result.append((draft, None))
            return result

        return replay

    def compare_proposals(batch, **options):
        control = propose(batch, **options)
        if len(batch) < 3:
            return control
        runner._orthrus_k16_m64_top1 = True
        try:
            candidate = propose(batch, **options)
        finally:
            runner._orthrus_k16_m64_top1 = False
        if candidate != control:
            raise AssertionError("M64 fusion produced different proposals on identical draft state")
        checks.append(len(batch))
        return candidate

    def measure(width, count, length, cap, *, compact=False, inline=False, oracle=None, keep=0):
        idle()
        runner._run_batch = native if width else ar
        runner._orthrus_k16_compact_top1 = False
        runner._orthrus_k16_m64_top1 = compact
        runner._orthrus_k32_inline_verify = inline
        prompts = inputs(count, length)
        if audit_proposals:
            runner._propose = compare_proposals
        else:
            runner._propose = oracle_replay(prompts, oracle, keep) if oracle is not None else propose
        runner.settings = replace(config, orthrus_verify_rows=width or orthrus_rows)
        engine.scheduler.speculative_tokens = 15 if width else 0
        before = runner.spec_stats.copy()
        ready = Barrier(count)

        def run(prompt):
            ready.wait(timeout=10)
            return stream(url, prompt, cap, ignore_eos=True)

        start = monotonic_ns()
        with ThreadPoolExecutor(max_workers=count) as clients:
            responses = list(clients.map(run, prompts))
        wall = monotonic_ns() - start
        idle()
        counters = {key: runner.spec_stats[key] - val for key, val in before.items()}
        return dict(verify_rows=width, m64_top1=compact, inline_restore=inline, replay_keep=keep, requests=count, input_tokens=length, output_tokens=cap,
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
        batch_sizes = (config.max_num_seqs,)
        for count in batch_sizes:
            for width, compact in ((0, False), (8, False)):
                measure(width, count, 128, 16, inline=bool(width))
            audit_proposals = True
            measure(8, count, 128, 18, inline=True)
            audit_proposals = False
            assert checks, "Warm sample failed to reach the M64 bucket"
            report["paired_proposal_batch_sizes"] = checks
            save()
            for j, length in enumerate((128, 1900)):
                baseline = measure(0, count, length, 64)
                oracle = [response["tokens"] for response in baseline["responses"]]
                report["rows"].append(baseline)
                save()
                for keep in (0, 10):
                    arms = [(8, True, False), (8, True, True)]
                    for width, inline, compact in arms if (j + bool(keep)) % 2 == 0 else arms[::-1]:
                        row = measure(width, count, length, 64, inline=inline, compact=compact, oracle=oracle if keep else None, keep=keep)
                        if [response["tokens"] for response in row["responses"]] != oracle:
                            report["mismatches"].append([count, length, width, inline, compact, keep])
                        report["rows"].append(row)
                        save()
                        stats = row["stats"]
                        print("m64", count, length, width, inline, compact, keep,
                              round(count * 64e9 / row["elapsed_ns"], 3), stats["rounds"],
                              stats["accepted"], stats["verify_calls"], flush=True)
        report["complete"] = True
        save()
    finally:
        server.should_exit = True
        thread.join(timeout=30)


if __name__ == "__main__":
    main()
