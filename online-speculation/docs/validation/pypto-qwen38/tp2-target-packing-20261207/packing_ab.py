"""Same-worker check of target input packing and draft-to-verifier overhead."""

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
    inputs = make_prompts(engine.tokenizer)
    output = Path("orthrus-phase-profile.json")
    report = {
        "identity": {
            "cards": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            "host": os.environ["BENCHMARK_NODE"],
            "source": Path("optimized-sha").read_text().strip(),
            "config": sha256(config.model_root / "config.json"),
            "weights_index": sha256(config.model_root / "model.safetensors.index.json"),
            "block": config.draft_width,
            "target_budget": config.max_num_batched_tokens,
            "prefill_threshold": config.long_prefill_token_threshold,
        },
        "samples": [], "complete": False,
    }
    engine.start()
    try:
        runner = engine.runner
        assert isinstance(runner, OrthrusRunner)
        metrics = Counter()
        dispatch = runner._worker_call
        draft_ids = {id(program) for program in runner.draft_programs.values()}
        propose = runner._propose
        target_program = runner.programs["target"]
        serve = runner._run_batch
        latest_draft_end = None

        def timed_dispatch(method, *args, **kwargs):
            nonlocal latest_draft_end
            if method != "run":
                return dispatch(method, *args, **kwargs)
            started = monotonic_ns()
            program = args[0]
            if program is target_program and latest_draft_end is not None:
                metrics["draft_to_target_ns"] += started - latest_draft_end
                metrics["draft_to_target_calls"] += 1
                latest_draft_end = None
            value = dispatch(method, *args, **kwargs)
            if id(program) in draft_ids:
                latest_draft_end = monotonic_ns()
                metrics["draft_dispatch_ns"] += latest_draft_end - started
                metrics["draft_dispatch_calls"] += 1
            return value

        runner._worker_call = timed_dispatch
        target, _, decisions = instrument(runner, "orthrus")
        for concurrency in (1, 8, 32):
            prompts = inputs[:40 if concurrency == 32 else max(4, 2 * concurrency)]
            limit = 128 if concurrency == 32 else 64
            runner._run_batch = super(OrthrusRunner, runner)._run_batch
            runner._orthrus_pack_ordinary_target = False
            try:
                truth = run(engine, prompts, concurrency, limit, rolling=True)["outputs"]
                wait_retirement(runner)
            finally:
                runner._run_batch = serve
            for index, (packed, replay) in enumerate(
                ((False, False), (True, False), (True, True), (False, True))
            ):
                runner._orthrus_pack_ordinary_target = packed
                target.clear()
                decisions.clear()
                metrics.clear()
                latest_draft_end = None
                if replay:
                    runner._propose = echo_draft(runner, prompts, truth, REPLAY["near"])
                try:
                    row = run(engine, prompts, concurrency, limit, rolling=True)
                    wait_retirement(runner)
                finally:
                    runner._propose = propose
                changed = first_difference(truth, row.pop("outputs"))
                row.update(arm="packed" if packed else "reference", pattern="near" if replay else "real",
                           repeat=index, first_difference=changed,
                           accepted_per_round=row["stats"]["accepted"] / max(1, row["stats"]["rounds"]),
                           draft_handoff=dict(metrics),
                           target_shapes=[dict(kind=kind, prefill=p, prefill_rows=pr, decode=d, decode_rows=dr,
                                               shape=shape, calls=ns[0], total_ns=ns[1], worker_ns=ns[2])
                                          for (kind, p, pr, d, dr, shape), ns in sorted(target.items())])
                report["samples"].append(row)
                write_json(output, report)
                print("Target packing", concurrency, packed, replay, row["tok_s"], dict(metrics), changed,
                      flush=True)
                assert changed is None
        mixed = []
        for packed in (False, True):
            runner._orthrus_pack_ordinary_target = packed
            row = run(engine, inputs[:12], 8, 32, rolling=True, mixed=True)
            wait_retirement(runner)
            mixed.append((row["outputs"], row["rng_hashes"]))
        assert mixed[0] == mixed[1]
        report["mixed_tokens_and_rng_exact"] = True
    finally:
        engine.stop()
    report["complete"] = True
    write_json(output, report)
