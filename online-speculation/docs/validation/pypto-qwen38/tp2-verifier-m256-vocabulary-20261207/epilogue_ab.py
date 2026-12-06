"""Check M256 verifier vocab decisions, rollback, and matched serving speed."""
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
from state_probe import check_high_slot_rollback


def main():
    config = ServingConfig.from_env()
    suite = unittest.defaultTestLoader.discover("pypto-serving-qwen3.8-27B/tests")
    tests = unittest.TextTestRunner().run(suite)
    assert tests.wasSuccessful()
    assert config.max_model_len == 1024 and config.max_num_seqs == 32
    engine = InferenceEngine(config)
    prompts = make_prompts(engine.tokenizer)[:40]
    output = Path("orthrus-phase-profile.json")
    report = {
        "source": Path("optimized-sha").read_text().strip(), "cards": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        "host": os.environ["BENCHMARK_NODE"], "cpu_tests": tests.testsRun,
        "config": sha256(config.model_root / "config.json"),
        "index": sha256(config.model_root / "model.safetensors.index.json"),
        "head_manifest": sha256(config.orthrus_head / "manifest.json"),
        "samples": [], "complete": False,
    }
    engine.start()
    runner = engine.runner
    original = runner._run_batch
    worker = runner._worker_call
    propose = runner._propose
    elapsed = Counter()
    modes = Counter()

    def dispatch(method, *args, **options):
        if method != "run" or args[0] is not runner.programs["target"]:
            return worker(method, *args, **options)
        if args[1].shape[-1] == 256 and int(args[-2]) == 13:
            mode = int(args[-1])
            modes[mode] += 1
            started = monotonic_ns()
            try:
                return worker(method, *args, **options)
            finally:
                elapsed[mode] += monotonic_ns() - started
        return worker(method, *args, **options)

    try:
        assert isinstance(runner, OrthrusRunner)
        state_prompts = prompts[:32]
        longest_prompt = max(state_prompts, key=len)
        # The state probe uses positions 255 through 263 on every request.
        state_prompts = [p + longest_prompt[len(p):264] if len(p) < 264 else p for p in state_prompts]
        report["cross_page"] = check_high_slot_rollback(runner, state_prompts)
        write_json(output, report)
        print("Exact cross-page verification decisions, KV and GDN state", flush=True)
        runner._orthrus_fuse_wide_target_top1 = False
        runner._worker_call = dispatch
        runner._run_batch = super(OrthrusRunner, runner)._run_batch
        try:
            reference = run(engine, prompts, 32, 128, rolling=True)["outputs"]
            wait_retirement(runner)
        finally:
            runner._run_batch = original
        for pattern, enabled in (("near", False), ("near", True), ("real", True), ("real", False)):
            runner._orthrus_fuse_wide_target_top1 = enabled
            modes.clear()
            elapsed.clear()
            if pattern == "near":
                runner._propose = echo_draft(runner, prompts, reference, REPLAY["near"])
            try:
                row = run(engine, prompts, 32, 128, rolling=True)
                wait_retirement(runner)
            finally:
                runner._propose = propose
            diff = first_difference(reference, row.pop("outputs"))
            assert bool(modes[3]) == enabled and modes[3 if enabled else 0] > 0, modes
            row.update(pattern=pattern, fused=enabled, first_difference=diff,
                       verify_vocab_routes=dict(modes), target_m256_ns=dict(elapsed),
                       accepted_per_round=row["stats"]["accepted"] / row["stats"]["rounds"])
            report["samples"].append(row)
            write_json(output, report)
            print("Verifier vocabulary", pattern, enabled, row["tok_s"], modes, diff, flush=True)
            assert diff is None
        sampled = []
        for enabled in (False, True):
            runner._orthrus_fuse_wide_target_top1 = enabled
            modes.clear()
            row = run(engine, prompts[:36], 32, 32, rolling=True, mixed=True)
            wait_retirement(runner)
            assert not modes[3]
            sampled.append((row["outputs"], row["rng_hashes"]))
        assert sampled[0] == sampled[1]
        report["mixed_tokens_and_rng_exact"] = report["complete"] = True
        write_json(output, report)
    finally:
        engine.stop()
