"""Same-worker check of paired projections in aligned wide target calls."""

from collections import Counter
import os
from pathlib import Path
from time import monotonic_ns

from benchmark_helpers import first_difference, run, sha256, write_json
from compare_native import make_prompts, wait_retirement
from matched_matrix import REPLAY, echo_draft
from phase_profile import instrument
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
from serving.orthrus.runner import OrthrusRunner


def main():
    config = ServingConfig.from_env()
    engine = InferenceEngine(config)
    prompts = make_prompts(engine.tokenizer)[:40]
    output = Path("orthrus-phase-profile.json")
    report = {
        "identity": {
            "cards": os.environ["ASCEND_RT_VISIBLE_DEVICES"], "host": os.environ["BENCHMARK_NODE"],
            "source": Path("optimized-sha").read_text().strip(),
            "config": sha256(config.model_root / "config.json"),
            "weights_index": sha256(config.model_root / "model.safetensors.index.json"),
            "head_manifest": sha256(config.orthrus_head / "manifest.json"),
            "context": config.max_model_len, "budget": config.max_num_batched_tokens,
            "chunk": config.long_prefill_token_threshold, "candidates": config.speculative_tokens,
        },
        "samples": [], "complete": False,
    }
    engine.start()
    try:
        runner = engine.runner
        assert isinstance(runner, OrthrusRunner)
        original = runner._run_batch
        propose = runner._propose
        target, _, _ = instrument(runner, "orthrus")
        worker = runner._worker_call
        routes = Counter()
        target_elapsed = Counter()
        active = {"verify": 0, "ordinary": 0}
        role = None
        execute = runner._execute

        def route(kind, slots, spans, positions, previous=None, snapshot_mode=0, fused=False):
            nonlocal role
            role = ("verify" if snapshot_mode else "ordinary") if kind == "target" else None
            try:
                return execute(kind, slots, spans, positions, previous, snapshot_mode, fused)
            finally:
                role = None

        def dispatch(method, *args, **options):
            if method != "run" or args[0] is not runner.programs["target"]:
                return worker(method, *args, **options)
            rows = args[1].shape[-1]
            projection = int(args[-2])
            if projection == 0 and ((role == "ordinary" and rows == 1024)
                                    or (role == "verify" and rows == 256)):
                projection = active[role]
                args = (*args[:-2], projection, args[-1])
            key = f"{role}/M{rows}/projection{projection}"
            routes[key] += 1
            begin = monotonic_ns()
            try:
                return worker(method, *args, **options)
            finally:
                target_elapsed[key] += monotonic_ns() - begin

        runner._execute = route
        runner._worker_call = dispatch
        runner._run_batch = super(OrthrusRunner, runner)._run_batch
        try:
            truth = run(engine, prompts, 32, 128, rolling=True)["outputs"]
            wait_retirement(runner)
        finally:
            runner._run_batch = original

        arms = (
            ("reference", 0, 0, "near"),
            ("paired-verification", 12, 0, "near"),
            ("paired-prefill", 0, 12, "near"),
            ("paired-all", 13, 13, "near"),
            ("reference", 0, 0, "real"),
            ("paired-all", 13, 13, "real"),
        )
        for name, verify, ordinary, pattern in arms:
            active.update(verify=verify, ordinary=ordinary)
            routes.clear()
            target_elapsed.clear()
            target.clear()
            if pattern == "near":
                runner._propose = echo_draft(runner, prompts, truth, REPLAY["near"])
            try:
                sample = run(engine, prompts, 32, 128, rolling=True)
                wait_retirement(runner)
            finally:
                runner._propose = propose
            changed = first_difference(truth, sample.pop("outputs"))
            if verify:
                assert routes[f"verify/M256/projection{verify}"] > 0
            if ordinary:
                assert routes[f"ordinary/M1024/projection{ordinary}"] > 0
            sample.update(arm=name, pattern=pattern, first_difference=changed,
                          routes=dict(routes), route_ns=dict(target_elapsed),
                          accepted_per_round=sample["stats"]["accepted"] / max(1, sample["stats"]["rounds"]))
            report["samples"].append(sample)
            write_json(output, report)
            print("Target pair", name, pattern, sample["tok_s"], sample["accepted_per_round"], changed,
                  {k: v for k, v in routes.items() if "projection1" in k}, flush=True)
            assert changed is None
        mixed = []
        for projection in (0, 13):
            active.update(verify=projection, ordinary=projection)
            sample = run(engine, prompts[:36], 32, 32, rolling=True, mixed=True)
            wait_retirement(runner)
            mixed.append((sample["outputs"], sample["rng_hashes"]))
        assert mixed[0] == mixed[1]
        report["mixed_tokens_and_rng_exact"] = True
    finally:
        engine.stop()
    report["complete"] = True
    write_json(output, report)
