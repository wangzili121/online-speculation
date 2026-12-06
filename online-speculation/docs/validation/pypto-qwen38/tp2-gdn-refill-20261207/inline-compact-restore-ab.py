"""Same-worker test of in-dispatch compact rollback for full greedy blocks."""
import os
from pathlib import Path
from collections import Counter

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
        execute = runner._execute
        restore_stats = Counter()

        def observed_execute(*args, **kwargs):
            result = execute(*args, **kwargs)
            layout = runner._last_layout or {}
            counts = layout.get("inline_restore_counts")
            if counts is not None:
                restore_stats["inline"] += 1
                restore_stats.update(f"accepted_{count}" for count in counts)
            return result

        runner._execute = observed_execute
        for concurrency in (1, 3, 8):
            prompts = inputs[:max(4, 2 * concurrency)]
            runner._run_batch = super(OrthrusRunner, runner)._run_batch
            try:
                truth = run(engine, prompts, concurrency, 64, rolling=True)["outputs"]
                wait_retirement(runner)
            finally:
                runner._run_batch = serve
            for index, fused in enumerate((False, True, True, False)):
                runner._inline_compact_restore = fused
                run(engine, prompts[:concurrency], concurrency, 8)
                wait_retirement(runner)
                target.clear()
                decisions.clear()
                restore_stats.clear()
                runner._propose = echo_draft(runner, prompts, truth, REPLAY["near"])
                try:
                    row = run(engine, prompts, concurrency, 64, rolling=True)
                    wait_retirement(runner)
                finally:
                    runner._propose = propose
                changed = first_difference(truth, row.pop("outputs"))
                calls = restore_stats["inline"]
                if fused:
                    assert calls > 0
                else:
                    assert calls == 0
                row.update(arm="inline" if fused else "control", repeat=index, first_difference=changed,
                           inline_calls=calls, accepted_counts=dict(restore_stats),
                           accepted_per_round=row["stats"]["accepted"] / max(1, row["stats"]["rounds"]),
                           verifier_dispatch_ns=sum(v[2] for k,v in target.items() if k[0] == "verify"))
                report["samples"].append(row)
                write_json(output, report)
                print("Inline compact restore", concurrency, fused, row["tok_s"], calls, changed, flush=True)
                assert changed is None
        mixed = []
        for fused in (False, True):
            runner._inline_compact_restore = fused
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
