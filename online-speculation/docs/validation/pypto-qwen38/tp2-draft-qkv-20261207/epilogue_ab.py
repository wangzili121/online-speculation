"""Compare shared draft QKV scheduling in the same resident TP2 model."""

from collections import Counter
import os
from pathlib import Path
from time import monotonic_ns
import unittest

from benchmark_helpers import first_difference, run, sha256, write_json
from compare_native import make_prompts, wait_retirement
from matched_matrix import REPLAY, echo_draft
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
from serving.orthrus.runner import OrthrusRunner


def main():
    config = ServingConfig.from_env()
    suite = unittest.defaultTestLoader.discover("pypto-serving-qwen3.8-27B/tests")
    tests = unittest.TextTestRunner().run(suite)
    assert tests.wasSuccessful()
    assert config.max_model_len == 1024 and config.max_num_seqs == 32
    engine = InferenceEngine(config)
    prompts = make_prompts(engine.tokenizer)[:40]
    path = Path("orthrus-phase-profile.json")
    report = {
        "source": Path("optimized-sha").read_text().strip(),
        "cards": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        "host": os.environ["BENCHMARK_NODE"], "cpu_tests": tests.testsRun,
        "config": sha256(config.model_root / "config.json"),
        "index": sha256(config.model_root / "model.safetensors.index.json"),
        "head_manifest": sha256(config.orthrus_head / "manifest.json"),
        "samples": [], "complete": False,
    }
    engine.start()
    runner = engine.runner
    assert isinstance(runner, OrthrusRunner)
    original = runner._run_batch
    worker = runner._worker_call
    propose = runner._propose
    calls = Counter()
    times = Counter()

    programs = {id(program): size for size, program in runner.draft_programs.items()}

    def dispatch(method, *args, **kwargs):
        if method == "run" and id(args[0]) in programs:
            size = programs[id(args[0])]
            mode = (size, int(args[-2]))
            calls[mode] += 1
            begin = monotonic_ns()
            try:
                return worker(method, *args, **kwargs)
            finally:
                times[mode] += monotonic_ns() - begin
        return worker(method, *args, **kwargs)

    runner._worker_call = dispatch
    try:
        for concurrency, workload in ((1, prompts[:8]), (32, prompts)):
            runner._run_batch = super(OrthrusRunner, runner)._run_batch
            try:
                expected = run(engine, workload, concurrency, 128, rolling=True)["outputs"]
                wait_retirement(runner)
            finally:
                runner._run_batch = original
            for pattern in ("near", "real"):
                for enabled in (False, True):
                    runner._fuse_draft_full_qkv = enabled
                    calls.clear()
                    times.clear()
                    if pattern == "near":
                        runner._propose = echo_draft(runner, workload, expected, REPLAY["near"])
                    try:
                        data = run(engine, workload, concurrency, 128, rolling=True)
                        wait_retirement(runner)
                    finally:
                        runner._propose = propose
                    diff = first_difference(expected, data.pop("outputs"))
                    expected_bucket = (1 if concurrency == 1 else 32, int(enabled))
                    assert calls[expected_bucket] > 0, (concurrency, enabled, pattern, calls)
                    assert bool(sum(n for (_, active), n in calls.items() if active)) == enabled
                    records = {f"{size}:{active}": {"calls": count, "elapsed_ns": times[size, active]}
                               for (size, active), count in calls.items()}
                    data.update(fused=enabled, pattern=pattern, first_difference=diff,
                                draft_qkv_dispatch=records,
                                accepted_per_round=data["stats"]["accepted"] / data["stats"]["rounds"])
                    report["samples"].append(data)
                    write_json(path, report)
                    print("Draft QKV projection", concurrency, enabled, pattern, data["tok_s"], calls, diff, flush=True)
                    assert diff is None
        samples = []
        for enabled in (False, True):
            runner._fuse_draft_full_qkv = enabled
            results = run(engine, prompts[:36], 32, 32, rolling=True, mixed=True)
            wait_retirement(runner)
            samples.append((results["outputs"], results["rng_hashes"]))
        assert samples[0] == samples[1]
        report["mixed_tokens_and_rng_exact"] = True
    finally:
        engine.stop()
    report["complete"] = True
    write_json(path, report)
