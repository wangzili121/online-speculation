"""Single-request greedy K16: same-worker profiles for actual and replayed acceptance."""
from collections import Counter
import json
import os
from pathlib import Path
import socket
from threading import Thread
from time import monotonic, monotonic_ns, sleep
from types import MethodType, SimpleNamespace
from unittest.mock import patch
from urllib.request import Request, urlopen

import uvicorn

from benchmark import fetch, stream
from serving import api
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
from serving.orthrus import runner as runner_module
from serving.profile import profile_span
from serving.runtime import TensorParallelRunner
from width_sources import local_prompts


def main():
    config = ServingConfig.from_env()
    assert config.fixed_k16_solo and config.orthrus_verify_rows == 16
    engine = InferenceEngine(config)
    runner = engine.runner
    compile_programs = runner.compile_programs
    make_draft_program = runner_module.make_draft_program
    drafts = {}

    def make_pair(**options):
        assert options["share_history_kv"]
        base = make_draft_program(**dict(options, share_history_kv=False))
        paired = make_draft_program(**options)

        def compile_pair(*args, **kwargs):
            drafts["base"] = base.compile(*args, **kwargs)
            drafts["paired"] = paired.compile(*args, **kwargs)
            return drafts["paired"]

        return SimpleNamespace(compile=compile_pair)

    def compile_both():
        with patch.object(runner_module, "make_draft_program", make_pair):
            programs = compile_programs()
        return programs + [drafts["base"]]

    runner.compile_programs = compile_both
    if os.environ.get("BENCH_COMPILE_ONLY") == "1":
        print(f"Compiled {len(runner.compile_programs())} programs", flush=True)
        return
    api.InferenceEngine = lambda _: engine
    output = Path(os.environ["BENCH_OUTPUT"])
    report = dict(complete=False, context=config.max_model_len, prefill_cap=config.long_prefill_token_threshold,
                  cards=os.environ["BENCH_PHYSICAL_CARDS"], source=os.environ["BENCH_SOURCE"],
                  rows=[], mismatches=[], proposal_checks=0, profiles=[])
    data = local_prompts(engine, Path(os.environ["BENCH_DATA"]), 2, output_budget=128)
    seeds = [p for group in data.values() for p in group]
    long = [tok for p in seeds for tok in p]
    long *= config.max_model_len // len(long) + 2
    lengths = [128, 1900, 2034, 3071, 3800, 6100, 7900]
    lengths = [n for n in lengths if n + 128 <= config.max_model_len]
    originals = runner._run_batch, runner._execute, runner._propose
    ar = MethodType(TensorParallelRunner._run_batch, runner)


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

    def send_profile(action):
        with urlopen(Request(url + f"/{action}_profile", method="POST"), timeout=30) as response:
            return json.load(response)

    def prompt_for(length, index):
        suffix = seeds[index % len(seeds)][-length:]
        return long[:length-len(suffix)] + suffix

    def measure(mode, prompt, cap, *, audit=False, profile=False, temperature=0):
        idle()
        spec, target, propose = originals
        runner._run_batch = ar if mode == "ar" else spec
        engine.scheduler.speculative_tokens = 0 if mode == "ar" else 15
        runner.draft_programs[1] = drafts["paired" if mode == "paired" else "base"]
        before = runner.spec_stats.copy()
        verify_ns = 0
        widths = Counter()

        def target_span(kind, slots, sequences, positions, *args, **kwargs):
            nonlocal verify_ns
            snapshot = kwargs.get("snapshot_mode", 0)
            if not snapshot:
                return target(kind, slots, sequences, positions, *args, **kwargs)
            width = len(sequences[0])
            with profile_span("orthrus.verify", cat="runtime", args={"positions": positions, "rows": width}):
                start = monotonic_ns()
                value = target(kind, slots, sequences, positions, *args, **kwargs)
                verify_ns += monotonic_ns() - start
                widths[snapshot] += 1
                return value

        def draft_span(batch, **kwargs):
            with profile_span("orthrus.draft", cat="runtime", args={"positions": [slot.position for slot, _ in batch]}):
                normal = propose(batch, **kwargs)
            if audit:
                original = runner.draft_programs[1]
                runner.draft_programs[1] = drafts["base" if mode == "paired" else "paired"]
                try:
                    check = propose(batch, **kwargs)
                finally:
                    runner.draft_programs[1] = original
                if check != normal:
                    raise AssertionError("Paired heads changed the draft candidates")
                report["proposal_checks"] += 1
            return normal

        runner._execute = target_span
        runner._propose = draft_span
        if profile:
            assert send_profile("start")["started"]
        try:
            response = stream(url, prompt, cap, ignore_eos=True, temperature=temperature)
            idle()
        finally:
            if profile:
                stopped = send_profile("stop")
                trace = f"trace-c1-i{len(prompt)}-v{mode}.json"
                Path(stopped["output"]).replace(output / trace)
                report["profiles"].append(dict(file=trace, events=stopped["events"]))
        stats = {key: runner.spec_stats[key] - value for key, value in before.items()}
        return dict(mode=mode, input_tokens=len(prompt), output_tokens=cap, temperature=temperature, forced_keep=None,
                    stats=stats, target_verify_ns=verify_ns, verify_snapshot_modes=dict(widths), **response)

    def store(row, reference):
        if row["tokens"] != reference:
            report["mismatches"].append([row["mode"], row["input_tokens"], row["forced_keep"]])
        report["rows"].append(row)
        save()
        rounds = row["stats"]["rounds"]
        print(row["input_tokens"], row["mode"], row["forced_keep"],
              round(row["output_tokens"] * 1e9 / row["elapsed_ns"], 3),
              "tpot", round(row["tpot_ms"], 3), "rounds", rounds, "mode counts", row["verify_snapshot_modes"],
              "exact", row["tokens"] == reference, flush=True)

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
        warm = prompt_for(128, 0)
        measure("ar", warm, 16)
        measure("base", warm, 20, audit=True)
        assert report["proposal_checks"]
        for index, length in enumerate(lengths):
            prompt = prompt_for(length, index)
            ar_row = measure("ar", prompt, 96)
            reference = ar_row["tokens"]
            store(ar_row, reference)
            for repeat in range(2):
                modes = ("base", "paired")
                for mode in modes if (index + repeat) % 2 == 0 else modes[::-1]:
                    store(measure(mode, prompt, 96), reference)
            audit = measure("paired", prompt, 24, audit=True)
            assert audit["tokens"] == reference[:24]
            save()
        for index, length in enumerate((2034, lengths[-1])):
            prompt = prompt_for(length, lengths.index(length))
            sampled = measure("base", prompt, 16, temperature=1)
            store(sampled, sampled["tokens"])
            same_seed = measure("paired", prompt, 16, temperature=1)
            store(same_seed, sampled["tokens"])
            assert same_seed["stats"]["accepted"] == sampled["stats"]["accepted"]
        for mode in ("base", "paired"):
            measure(mode, prompt_for(lengths[-1], len(lengths) - 1), 24, profile=True)
        report["complete"] = True
        save()
    finally:
        server.should_exit = True
        thread.join(timeout=30)


if __name__ == "__main__":
    main()
