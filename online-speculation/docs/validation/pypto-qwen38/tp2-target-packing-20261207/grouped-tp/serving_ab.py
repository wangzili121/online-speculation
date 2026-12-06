"""A/B only the M256 reduction topology in one real TP2 worker."""

import os
from pathlib import Path
from statistics import median
from time import monotonic_ns
from unittest.mock import patch

import torch

from benchmark_helpers import first_difference, run, sha256, write_json
from compare_native import make_prompts, wait_retirement
from history_probe import build_work
from matched_matrix import REPLAY, echo_draft
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
import serving.orthrus.runner as orthrus

def load_both(runner, compile_base):
    original = orthrus.make_draft_program
    control = []

    def factory(**kwargs):
        entry = original(**kwargs)
        if kwargs["batch_size"] != 32:
            return entry
        baseline = original(**kwargs, grouped_m256=False)

        class Entries:
            def compile(self, *args, **compile_options):
                control.append(baseline.compile(*args, **compile_options))
                return entry.compile(*args, **compile_options)

        return Entries()

    with patch.object(orthrus, "make_draft_program", factory):
        programs = compile_base(runner)
    assert len(control) == 1
    runner.m256_baseline = control[0]
    return [*programs, control[0]]


def check_draft(runner, engine, arms):
    admitted = []
    try:
        work, histories = build_work(engine, admitted)
        cases = []
        store = runner.draft_output[32][1][0]
        for live in (20, 32):
            results = {}
            timing = {name: [] for name in arms}
            for name, program in arms.items():
                runner.draft_programs[32] = program
                candidate = runner._propose(work[:live])
                logits = [torch.cat((runner._read_sampling_logits(store, index * 8, 4),
                                     runner._read_sampling_logits(store, index * 8 + 4, 3)))
                          for index in range(live)]
                results[name] = (candidate, logits)
            control, grouped = results["control"], results["grouped"]
            assert control[0] == grouped[0]
            assert all(torch.equal(lhs, rhs) for lhs, rhs in zip(control[1], grouped[1], strict=True))
            for name in ("control", "grouped", "grouped", "control"):
                runner.draft_programs[32] = arms[name]
                begin = monotonic_ns()
                runner._propose(work[:live])
                timing[name].append((monotonic_ns() - begin) / 1e6)
            cases.append(dict(live=live, contexts=histories[:live], bitwise_equal=True,
                              logit_shape=[live, 7, 248320], samples_ms=timing,
                              median_ms={k:median(v) for k,v in timing.items()}))
        return cases
    finally:
        for req in reversed(admitted):
            runner.release(req)


def main():
    config = ServingConfig.from_env()
    engine = InferenceEngine(config)
    prompts = make_prompts(engine.tokenizer)[:40]
    report = {
        "identity": {
            "cards": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            "host": os.environ["BENCHMARK_NODE"],
            "source": Path("optimized-sha").read_text().strip(),
            "config": sha256(config.model_root / "config.json"),
            "weights_index": sha256(config.model_root / "model.safetensors.index.json"),
            "head_manifest": sha256(config.orthrus_head / "manifest.json"),
        },
        "samples": [], "complete": False,
    }
    output = Path("orthrus-phase-profile.json")
    base_compile = orthrus.OrthrusRunner.compile_programs
    with patch.object(orthrus.OrthrusRunner, "compile_programs", lambda runner: load_both(runner, base_compile)):
        engine.start()
    try:
        runner = engine.runner
        baseline = runner.m256_baseline
        grouped = runner.draft_programs[32]
        arms = {"control":baseline,"grouped":grouped}
        report["exact_draft"] = check_draft(runner, engine, arms)
        write_json(output, report)
        print("Wide draft exact", report["exact_draft"], flush=True)

        serve = runner._run_batch
        runner._run_batch = super(orthrus.OrthrusRunner, runner)._run_batch
        try:
            truth = run(engine, prompts, 32, 128, rolling=True)["outputs"]
            wait_retirement(runner)
        finally:
            runner._run_batch = serve
        propose = runner._propose
        for arm, replay in (("control", False), ("grouped", False), ("grouped", True), ("control", True)):
            runner.draft_programs[32] = arms[arm]
            if replay:
                runner._propose = echo_draft(runner, prompts, truth, REPLAY["near"])
            try:
                row = run(engine, prompts, 32, 128, rolling=True)
                wait_retirement(runner)
            finally:
                runner._propose = propose
            changed = first_difference(truth, row.pop("outputs"))
            row.update(arm=arm, pattern="near" if replay else "real", first_difference=changed,
                       accepted_per_round=row["stats"]["accepted"] / max(1, row["stats"]["rounds"]))
            report["samples"].append(row)
            write_json(output, report)
            print("Wide draft serving", arm, replay, row["tok_s"], row["accepted_per_round"], changed, flush=True)
            assert changed is None
        traces = []
        for name, program in arms.items():
            runner.draft_programs[32] = program
            result = run(engine, prompts[:36], 32, 32, rolling=True, mixed=True)
            wait_retirement(runner)
            traces.append((result["outputs"], result["rng_hashes"]))
        assert traces[0] == traces[1]
        report["mixed_tokens_and_rng_exact"] = True
    finally:
        engine.stop()
    report["complete"] = True
    write_json(output, report)
