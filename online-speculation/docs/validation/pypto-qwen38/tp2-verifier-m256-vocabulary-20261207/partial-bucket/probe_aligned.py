"""Compare partial B32 verifier decisions and serving with the released route."""

from collections import defaultdict
import os
from pathlib import Path
from time import monotonic_ns

from benchmark_helpers import first_difference, run, sha256, write_json
from compare_native import make_prompts, wait_retirement
from matched_matrix import REPLAY, echo_draft
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
from serving.orthrus.runner import OrthrusRunner
from state_probe import check_high_slot_rollback


def main():
    config = ServingConfig.from_env()
    assert config.max_num_seqs == 32 and config.max_model_len == 1024
    engine = InferenceEngine(config)
    prompts = make_prompts(engine.tokenizer)[:40]
    output = Path("orthrus-aligned-state.json")
    report = {
        "source": Path("release-sha").read_text().strip(),
        "cards": os.environ["ASCEND_RT_VISIBLE_DEVICES"], "host": os.environ["BENCHMARK_NODE"],
        "config": sha256(config.model_root / "config.json"),
        "index": sha256(config.model_root / "model.safetensors.index.json"),
        "head": sha256(config.orthrus_head / "manifest.json"),
        "prefill_cap": config.long_prefill_token_threshold,
        "max_batched_tokens": config.max_num_batched_tokens,
        "cross_page": [], "samples": [], "complete": False,
    }
    engine.start()
    runner = engine.runner
    assert isinstance(runner, OrthrusRunner) and runner.compact_verify_capacity == 32
    execute = runner._execute
    worker_call = runner._worker_call
    run_batch = runner._run_batch
    propose = runner._propose
    shape = None
    routed = defaultdict(lambda: [0, 0])

    def execute_with_shape(kind, slots, sequences, positions, *args, **kwargs):
        nonlocal shape
        if kind == "target" and kwargs.get("snapshot_mode") == 2 and 17 <= len(slots) < 32:
            shape = len(slots)
        try:
            return execute(kind, slots, sequences, positions, *args, **kwargs)
        finally:
            shape = None

    def trace_dispatch(method, *args, **kwargs):
        if method != "run" or shape is None or args[0] is not runner.programs["target"]:
            return worker_call(method, *args, **kwargs)
        rows, top1, projection = args[1].shape[-1], int(args[-1]), int(args[-2])
        group = routed[shape, rows, top1, projection]
        start = monotonic_ns()
        result = worker_call(method, *args, **kwargs)
        group[0] += 1
        group[1] += monotonic_ns() - start
        return result

    try:
        state_prompts = [p + prompts[0][:max(0, 264 - len(p))] for p in prompts]
        assert min(map(len, state_prompts)) >= 264
        for active in (17, 24, 31):
            report["cross_page"].extend(check_high_slot_rollback(runner, state_prompts[:active]))
            write_json(output, report)
            print("Partial verifier state", active, "exact", flush=True)

        runner._execute = execute_with_shape
        runner._worker_call = trace_dispatch
        for concurrency in (24, 31):
            runner._run_batch = super(OrthrusRunner, runner)._run_batch
            reference = run(engine, prompts, concurrency, 128, rolling=True)["outputs"]
            wait_retirement(runner)
            runner._run_batch = run_batch
            for label, enabled in (("near", False), ("near", True), ("real", True), ("real", False)):
                runner._orthrus_fuse_partial_wide_target_top1 = enabled
                routed.clear()
                if label == "near":
                    runner._propose = echo_draft(runner, prompts, reference, REPLAY["near"])
                try:
                    row = run(engine, prompts, concurrency, 128, rolling=True)
                    wait_retirement(runner)
                finally:
                    runner._propose = propose
                changed = first_difference(reference, row.pop("outputs"))
                assert routed and any(key[2] == 3 for key in routed) == enabled, dict(routed)
                route_summary = [dict(active=active, rows=rows, mode=mode, projection=projection,
                                      calls=elapsed[0], worker_ns=elapsed[1])
                                 for (active, rows, mode, projection), elapsed in sorted(routed.items())]
                row.update(pattern=label, partial_fusion=enabled, first_difference=changed, routes=route_summary,
                           accepted_per_round=row["stats"]["accepted"]/row["stats"]["rounds"])
                report["samples"].append(row)
                write_json(output, report)
                print("Partial verifier serving", concurrency, label, enabled, row["tok_s"], changed, flush=True)
                assert changed is None

        sampled = []
        for enabled in (False, True):
            runner._orthrus_fuse_partial_wide_target_top1 = enabled
            row = run(engine, prompts, 31, 32, rolling=True, mixed=True)
            wait_retirement(runner)
            sampled.append((row["outputs"], row["rng_hashes"]))
        assert sampled[0] == sampled[1]
        report["mixed_tokens_and_rng_exact"] = report["complete"] = True
        write_json(output, report)
    finally:
        engine.stop()
