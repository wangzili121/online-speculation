"""Same-worker test of reusing fixed-capacity Orthrus target logits."""
from collections import Counter
import os
from pathlib import Path

from benchmark_helpers import first_difference, run, sha256, write_json
from compare_native import make_prompts, wait_retirement
from matched_matrix import REPLAY, echo_draft
from phase_profile import instrument
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
from serving.orthrus.runner import OrthrusRunner, TP_VOCAB


def main():
    config = ServingConfig.from_env()
    engine = InferenceEngine(config)
    inputs = make_prompts(engine.tokenizer)
    output = Path("orthrus-phase-profile.json")
    report = {
        "identity": {
            "cards": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            "host": os.environ["BENCHMARK_NODE"],
            "source": Path("optimized-sha").read_text().strip(),
            "config": sha256(config.model_root / "config.json"),
            "weights_index": sha256(config.model_root / "model.safetensors.index.json"),
        },
        "samples": [], "complete": False,
    }
    engine.start()
    try:
        runner = engine.runner
        assert isinstance(runner, OrthrusRunner)
        target, _, decisions = instrument(runner, "orthrus")
        serve = runner._run_batch
        propose = runner._propose
        worker_call = runner._worker_call
        allocate = runner._allocate
        allocation_counts = Counter()

        def worker_call_counted(method, *args, **kwargs):
            if method == "free_tensor":
                allocation_counts["free_shard"] += 1
            return worker_call(method, *args, **kwargs)

        def allocate_counted(shape, dtype, hosts=None):
            allocation_counts[tuple(shape)] += 1
            return allocate(shape, dtype, hosts)

        runner._worker_call = worker_call_counted
        runner._allocate = allocate_counted
        for concurrency in (8, 32):
            prompts = inputs[:(40 if concurrency == 32 else 2 * concurrency)]
            limit = 128 if concurrency == 32 else 64
            runner._run_batch = super(OrthrusRunner, runner)._run_batch
            try:
                truth = run(engine, prompts, concurrency, limit, rolling=True)["outputs"]
                wait_retirement(runner)
            finally:
                runner._run_batch = serve
            for index, reuse in enumerate((False, True, True, False)):
                runner._reuse_target_logit_storage = reuse
                run(engine, prompts[:concurrency], concurrency, 8)
                wait_retirement(runner)
                target.clear()
                decisions.clear()
                allocation_counts.clear()
                runner._propose = echo_draft(runner, prompts, truth, REPLAY["near"])
                try:
                    row = run(engine, prompts, concurrency, limit, rolling=True)
                    wait_retirement(runner)
                finally:
                    runner._propose = propose
                changed = first_difference(truth, row.pop("outputs"))
                row.update(arm="reuse" if reuse else "control", repeat=index, first_difference=changed,
                           logit_allocations=allocation_counts[runner.target_decision_rows, TP_VOCAB],
                           allocation_calls=sum(n for key,n in allocation_counts.items() if key != "free_shard"),
                           freed_shards=allocation_counts["free_shard"],
                           accepted_per_round=row["stats"]["accepted"] / max(1, row["stats"]["rounds"]),
                           verifier_dispatch_ns=sum(v[2] for k,v in target.items() if k[0] == "verify"))
                report["samples"].append(row)
                write_json(output, report)
                print("Scratch", concurrency, reuse, row["tok_s"], row["logit_allocations"], changed, flush=True)
                assert changed is None
        mixed = []
        for reuse in (False, True):
            runner._reuse_target_logit_storage = reuse
            target.clear()
            decisions.clear()
            row = run(engine, inputs[:8], 4, 32, rolling=True, mixed=True)
            wait_retirement(runner)
            mixed.append((row["outputs"], row["rng_hashes"]))
        assert mixed[0] == mixed[1]
        report["mixed_tokens_and_rng_exact"] = True
    finally:
        engine.stop()
    report["complete"] = True
    write_json(output, report)
