"""Exercise real refill capacity transitions and rollback on the release candidate."""
from collections import Counter
import os
from pathlib import Path

from benchmark_helpers import first_difference, run, write_json
from compare_native import make_prompts, wait_retirement
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
from serving.orthrus.runner import OrthrusRunner
from state_probe import check_high_slot_rollback


def main():
    engine = InferenceEngine(ServingConfig.from_env())
    inputs = make_prompts(engine.tokenizer)
    path = Path("orthrus-capacity-qualification.json")
    report = {"source": Path("optimized-sha").read_text().strip(),
              "cards": os.environ["ASCEND_RT_VISIBLE_DEVICES"], "complete": False, "cases": []}
    engine.start()
    try:
        runner = engine.runner
        assert isinstance(runner, OrthrusRunner)
        ordinary = super(OrthrusRunner, runner)._run_batch
        speculate = runner._run_batch
        admit = runner.admit
        admissions = Counter()
        peak = 0

        def tracked(request):
            nonlocal peak
            prefix = admit(request)
            admissions[runner.requests[request.request_id]["slot"]] += 1
            peak = max(peak, len(runner.requests))
            return prefix

        runner.admit = tracked
        for concurrency in (5, 7, 9, 16, 17, 20, 24, 31):
            prompts = inputs[:concurrency + 5]
            runner._run_batch = ordinary
            try:
                ref = run(engine, prompts, concurrency, 24, rolling=True)["outputs"]
                wait_retirement(runner)
            finally:
                runner._run_batch = speculate
            admissions.clear()
            peak = 0
            sample = run(engine, prompts, concurrency, 24, rolling=True)
            wait_retirement(runner)
            difference = first_difference(ref, sample["outputs"])
            reused = sum(n - 1 for n in admissions.values())
            result = dict(concurrency=concurrency, requests=len(prompts), peak_active=peak,
                          reused_slots=reused, first_difference=difference,
                          greedy_exact=difference is None)
            report["cases"].append(result)
            write_json(path, report)
            print("Capacity", result, flush=True)
            assert peak == concurrency and reused > 0 and difference is None, result

        histories = [prompt for prompt in inputs if len(prompt) >= 264][:8]
        assert len(histories) == 8
        report["high_slot_rollback"] = check_high_slot_rollback(runner, histories)
    finally:
        engine.stop()
    report["complete"] = True
    write_json(path, report)
    print("Capacity and eight cross-page accepted lengths checked", flush=True)
