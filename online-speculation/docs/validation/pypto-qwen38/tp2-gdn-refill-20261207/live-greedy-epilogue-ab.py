"""Same-worker test of target greedy epilogue selection for a 32-slot pool."""
import os
from pathlib import Path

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
        for concurrency in (1, 2, 4, 8):
            prompts = inputs[:max(4, 2 * concurrency)]
            runner._run_batch = super(OrthrusRunner, runner)._run_batch
            try:
                truth = run(engine, prompts, concurrency, 64, rolling=True)["outputs"]
                wait_retirement(runner)
            finally:
                runner._run_batch = serve
            for index, fused in enumerate((False, True, True, False)):
                runner._orthrus_live_fused_top1 = fused
                run(engine, prompts[:concurrency], concurrency, 8)
                wait_retirement(runner)
                target.clear()
                decisions.clear()
                runner._propose = echo_draft(runner, prompts, truth, REPLAY["near"])
                try:
                    row = run(engine, prompts, concurrency, 64, rolling=True)
                    wait_retirement(runner)
                finally:
                    runner._propose = propose
                changed = first_difference(truth, row.pop("outputs"))
                fused_calls = sum(n for (top1, _), n in decisions.items() if top1)
                if not fused:
                    assert fused_calls == 0
                if fused and concurrency <= 4:
                    assert fused_calls > 0
                row.update(arm="fused" if fused else "control", repeat=index, first_difference=changed,
                           fused_calls=fused_calls,
                           accepted_per_round=row["stats"]["accepted"] / max(1, row["stats"]["rounds"]),
                           verifier_dispatch_ns=sum(v[2] for k,v in target.items() if k[0] == "verify"))
                report["samples"].append(row)
                write_json(output, report)
                print("Epilogue", concurrency, fused, row["tok_s"], fused_calls, changed, flush=True)
                assert changed is None
        mixed = []
        for fused in (False, True):
            runner._orthrus_live_fused_top1 = fused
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
