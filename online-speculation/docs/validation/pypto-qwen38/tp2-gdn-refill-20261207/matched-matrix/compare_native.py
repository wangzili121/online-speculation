"""Validate request refill and state isolation with 32 resident slots."""

from collections import Counter
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
from time import monotonic, monotonic_ns, sleep
from types import MethodType
import unittest

from benchmark_helpers import first_difference, run, sha256, weight_samples, write_json
from state_probe import check_high_slot_rollback
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine


def make_prompts(tokenizer):
    questions = json.loads(Path("gsm8k-flow.json").read_text())
    text = "Earlier practice problems for background only.\n" + "\n".join(questions[:12])
    background = tokenizer.encode(text + text, add_special_tokens=False)
    prompts = []
    for i in range(44):
        marker = "QWEN_BENCHMARK_BACKGROUND_SLOT_12"
        task = f"{marker}\n\nPractice problem {i + 1}. Solve this problem only.\n{questions[i % len(questions)]}"
        messages = [{"role": "user", "content": task}]
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, enable_thinking=False, add_generation_prompt=True)
        left, right = (tokenizer.encode(part, add_special_tokens=False) for part in rendered.split(marker))
        length = 249 + (i % 8) * 16
        pad = length - len(left) - len(right)
        assert 0 <= pad <= len(background)
        prompts.append(left + background[:pad] + right)
    return prompts


def wait_retirement(runner):
    deadline = monotonic() + 10
    while runner.requests and monotonic() < deadline:
        sleep(0.01)
    assert not runner.requests, "Requests still own their cache slots"


def track_slots(runner):
    admissions = []
    launches = Counter()
    counts = {"peak_live": 0}
    stage_ns = Counter()
    admit, execute = runner.admit, runner._execute
    trace = os.environ.get("TRACE_32") == "1"
    general = os.environ.get("FORCE_GENERAL_32") == "1"
    runner._trace_large_warmup = trace
    from collections import deque
    recent_launches = deque(maxlen=8)
    original_call = runner._worker_call
    current_target = None

    def capture_dispatch(method, *args, **kwargs):
        if method != "run" or not args:
            return original_call(method, *args, **kwargs)
        program = args[0]
        draft = next((size for size, item in runner.draft_programs.items() if item is program), None)
        entry = {"program": str(program.output_dir),
                 "kind": "draft" if draft else "target" if program is runner.programs["target"] else "state",
                 "draft_bucket": draft,
                 "shape": list(args[1].shape)}
        if entry["kind"] == "target":
            entry.update(metadata=current_target, projection_mode=int(args[-2]), top1_mode=int(args[-1]))
        recent_launches.append(entry)
        try:
            return original_call(method, *args, **kwargs)
        except BaseException as error:
            write_json(Path("failed-dispatch.json"), {
                "current": entry, "recent_launches": list(recent_launches), "error": repr(error),
            })
            print("failed dispatch", entry, flush=True)
            raise

    runner._worker_call = capture_dispatch
    if (trace or general) and runner.settings.speculative_method == "orthrus":
        device_call = runner._worker_call

        def traced_dispatch(method, *args, **kwargs):
            if method == "run" and args:
                program = args[0]
                if program is runner.programs["target"]:
                    if general and args[-2] in (2, 3, 4, 5, 6):
                        args = (*args[:-2], 0, args[-1])
                    if runner._trace_large_warmup:
                        print("target dispatch", tuple(args[1].shape), "qkv", args[-2],
                              "top1", args[-1], flush=True)
                elif runner._trace_large_warmup and any(program is draft for draft in runner.draft_programs.values()):
                    print("draft dispatch", tuple(args[1].shape), flush=True)
            return device_call(method, *args, **kwargs)

        runner._worker_call = traced_dispatch

    def tracked_admit(request):
        value = admit(request)
        admissions.append(runner.requests[request.request_id]["slot"])
        counts["peak_live"] = max(counts["peak_live"], len(runner.requests))
        return value

    snap_arg = inspect.signature(execute).parameters.get("snapshot_mode")
    assert snap_arg is not None

    def tracked_execute(kind, slots, sequences, positions, previous=None, snapshot_mode=0, fused=False):
        nonlocal current_target
        current_target = {
            "positions": list(positions), "counts": [len(span) for span in sequences],
            "phases": [slot.phase for slot in slots], "snapshot": snapshot_mode,
        }
        if kind == "target" and snapshot_mode:
            launches[len(slots)] += 1
        start = monotonic_ns()
        if runner._trace_large_warmup:
            print("execute", kind, len(slots), tuple(map(len, sequences)),
                  tuple(slot.phase for slot in slots), tuple(positions), snapshot_mode, flush=True)
        try:
            return execute(kind, slots, sequences, positions, previous, snapshot_mode, fused)
        finally:
            elapsed = monotonic_ns() - start
            stage_ns["verify" if snapshot_mode else "ordinary"] += elapsed
            if not snapshot_mode:
                prefills = sum(slot.phase == "prefill" for slot in slots)
                mode = "prefill" if prefills == len(slots) else ("mixed" if prefills else "decode")
                stage_ns[f"ordinary_{mode}"] += elapsed

    runner.admit, runner._execute = tracked_admit, tracked_execute
    return admissions, launches, counts, stage_ns


def check_context_edge(engine, prompts):
    from serving.runtime import TensorParallelRunner

    runner = engine.runner
    source = list(prompts[0])
    edge = (source * 5)[:1016]
    assert len(edge) == 1016
    original = runner._run_batch
    rows = []
    for cohort, sampled in (([edge], False), ([edge, edge], True)):
        concurrency = len(cohort)
        runner._run_batch = MethodType(TensorParallelRunner._run_batch, runner)
        try:
            reference = run(engine, cohort, concurrency, 8, rolling=False, mixed=sampled)
            wait_retirement(runner)
        finally:
            runner._run_batch = original
        result = run(engine, cohort, concurrency, 8, rolling=False, mixed=sampled)
        wait_retirement(runner)
        assert reference["outputs"] == result["outputs"]
        assert reference["rng_hashes"] == result["rng_hashes"]
        assert result["stats"]["verify_calls"] <= 1, result["stats"]
        rows.append({"prompt_tokens": len(edge), "output_tokens": 8, "mixed": sampled,
                     "exact": True, "verify_calls": result["stats"]["verify_calls"]})
    return rows


def main():
    mode = sys.argv[1]
    config = ServingConfig.from_env()
    assert config.max_num_seqs == 32
    if mode == "orthrus":
        tests = unittest.defaultTestLoader.discover("pypto-serving-qwen3.8-27B/tests")
        result = unittest.TextTestRunner().run(tests)
        assert result.wasSuccessful()
    engine = InferenceEngine(config)
    if mode == "orthrus" and os.environ.get("FORCE_EXTERNAL_32") == "1":
        engine.runner._inline_verify_restore = False
    prompts = make_prompts(engine.tokenizer)
    identity = {
        "cards": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        "host": os.environ["BENCHMARK_NODE"],
        "tp": len(config.devices),
        "model_config_sha256": sha256(config.model_root / "config.json"),
        "model_index_sha256": sha256(config.model_root / "model.safetensors.index.json"),
        "prompts_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        "max_live": config.max_num_seqs,
        "budget": config.max_num_batched_tokens,
        "prefill_cap": config.long_prefill_token_threshold,
    }
    def comparable_oracle(reference):
        return reference["identity"] | {"cards": identity["cards"]} == identity

    report = dict(identity=identity, mode=mode, samples=[],
                  performance_lane="correctness only, stored AR oracle on NPU 3/4")
    if mode == "orthrus":
        report.update(release=Path("optimized-sha").read_text().strip(),
                      head_manifest=sha256(config.orthrus_head / "manifest.json"),
                      head_weight_samples=weight_samples(config.orthrus_head),
                      cpu_tests=result.testsRun)
        reference = json.loads(Path("ar-warm.json").read_text())
        assert reference["complete"]
        assert comparable_oracle(reference)
        report["reference_cards"] = reference["identity"]["cards"]
        references = {row["concurrency"]: row["outputs"] for row in reference["samples"]}
    else:
        report["release"] = Path("../native-sha").read_text().strip()
        references = {}
        if mode == "mtp3":
            reference = json.loads(Path("ar-warm.json").read_text())
            assert reference["complete"] and reference["identity"] == identity
            references = {row["concurrency"]: row["outputs"] for row in reference["samples"]}
    path = Path(f"{mode}-warm.json")

    long_ar = json.loads(Path("ar-long.json").read_text())
    assert long_ar["complete"] and comparable_oracle(long_ar)
    report["long_reference_cards"] = long_ar["identity"]["cards"]
    reference_long = long_ar["samples"][0]["outputs"]

    engine.start()
    print("startup ready", mode, flush=True)
    try:
        runner = engine.runner
        admissions, launches, counts, stage_ns = track_slots(runner)
        max_verify_requests = int(os.environ.get("FORCE_MICROBATCH_32", 0))
        if mode == "orthrus" and max_verify_requests:
            def split_decode(slots, publish_outputs=None):
                if len(slots) <= max_verify_requests or any(slot.phase == "prefill" for slot in slots):
                    return default_batch(slots, publish_outputs)
                outputs = []
                for start in range(0, len(slots), max_verify_requests):
                    outputs.extend(default_batch(slots[start:start + max_verify_requests]))
                return outputs
            default_batch = runner._run_batch
            runner._run_batch = split_decode
        if mode == "orthrus" and os.environ.get("FIRST_RESTORE_32") == "1":
            report["high_slot_rollback"] = check_high_slot_rollback(runner, prompts[2:4])
            write_json(path, report)
            print("high slot rollback", report["high_slot_rollback"], flush=True)
        run(engine, prompts[:32], 32, 8, rolling=False)
        wait_retirement(runner)
        runner._trace_large_warmup = False
        profile_only = os.environ.get("BOUNDARY_32") == "1"
        if mode == "orthrus" and profile_only:
            report["context_edge"] = check_context_edge(engine, prompts)
            print("context edge", report["context_edge"], flush=True)
        proposal = runner._propose if mode == "orthrus" else None
        native_batch = runner._run_batch
        report["device_admission"] = runner.admission
        for concurrency, out_tokens in ((9, 40), (16, 40), (24, 40), (32, 40), (32, 128)):
            expected = reference_long if out_tokens == 128 else references[concurrency]
            cohort = prompts[:concurrency + min(8, 44 - concurrency)]
            patterns = ("replay_wide", "real_wide") if out_tokens == 40 and concurrency == 32 else ("replay_wide",)
            
            for pattern in patterns:
                split_shapes = Counter()
                admissions.clear()
                launches.clear()
                stage_ns.clear()
                counts["peak_live"] = 0
                if pattern.startswith("replay"):
                    answers = {tuple(ids): (index, output) for index, (ids, output) in
                               enumerate(zip(cohort, expected, strict=True))}
                    seen = Counter()

                    def replay(batch, **kwargs):
                        actual = proposal(batch, **kwargs)
                        replaced = []
                        lengths = (4, 5, 5, 5, 5, 5, 5, 5)
                        for (slot, number), (tokens, law) in zip(batch, actual, strict=True):
                            assert law is None and len(tokens) == number
                            index, output = answers[tuple(slot.request.prompt_ids)]
                            ordinal = seen[slot.request.request_id]
                            seen[slot.request.request_id] += 1
                            keep = min(number, lengths[(index + ordinal) % len(lengths)])
                            start = slot.generated_count
                            ids = output[start:start + keep]
                            if keep < number:
                                ids = [*ids, (output[start + keep] + 1) % 248320, *tokens[keep + 1:]]
                            replaced.append((ids, None))
                        return replaced

                    runner._propose = replay
                if pattern == "replay_split":
                    def separate_small_prefill(slots, publish_outputs=None):
                        prefill = [i for i, slot in enumerate(slots) if slot.phase == "prefill"]
                        decode = [i for i, slot in enumerate(slots) if slot.phase == "decode"]
                        if len(decode) < 8 or not 0 < len(prefill) <= len(decode) // 2:
                            return native_batch(slots, publish_outputs)
                        split_shapes[len(prefill), len(decode)] += 1
                        output = [None] * len(slots)
                        for indices in (prefill, decode):
                            results = native_batch([slots[i] for i in indices])
                            for index, result in zip(indices, results, strict=True):
                                output[index] = result
                        return output
                    runner._run_batch = separate_small_prefill
                scheduler = engine.scheduler
                schedule = scheduler._batch_slots
                if pattern == "replay_defer":
                    preceding_deferral = False

                    def defer_prefill_once(*args, **kwargs):
                        nonlocal preceding_deferral
                        slots = schedule(*args, **kwargs)
                        decodes = [slot for slot in slots if slot.phase == "decode"]
                        prefill = len(slots) - len(decodes)
                        if not preceding_deferral and len(decodes) >= 8 and prefill:
                            preceding_deferral = True
                            split_shapes[prefill, len(decodes)] += 1
                            return decodes
                        preceding_deferral = False
                        return slots

                    scheduler._batch_slots = defer_prefill_once
                try:
                    row = run(engine, cohort, concurrency, out_tokens, rolling=True)
                finally:
                    scheduler._batch_slots = schedule
                    runner._run_batch = native_batch
                    if proposal is not None:
                        runner._propose = proposal
                wait_retirement(runner)
                stats = row["stats"]
                difference = first_difference(expected, row["outputs"])
                row.update(counts, pattern=pattern, output_tokens=out_tokens, physical_slots=sorted(set(admissions)),
                           reused_slots=len(admissions) - len(set(admissions)),
                           speculative_batch_sizes=dict(launches), target_stage_ns=dict(stage_ns),
                           first_difference=difference,
                           mixed_phase_splits={str(k): v for k, v in split_shapes.items()},
                           accepted_per_round=stats["accepted"] / stats["rounds"]
                           if mode == "orthrus" and stats["rounds"] else None)
                report["samples"].append(row)
                write_json(path, report)
                if mode == "orthrus":
                    assert difference is None, (concurrency, difference)
                    assert stats["verify_calls"] and max(launches) <= 8, row
                assert counts["peak_live"] == concurrency and row["reused_slots"] > 0, row
                print("continuous", mode, concurrency, out_tokens, pattern, round(row["tok_s"], 2),
                      row["accepted_per_round"], row["reused_slots"], dict(launches), difference, flush=True)
        if mode == "orthrus":
            from context_probe import probe
            observed = probe(engine)
            assert observed == probe(engine, expected=len(observed[0][1]))
            report["context_tail_isolation"] = {"committed": observed[1], "rng_exact": True,
                                                "tokens": observed[0], "speculative_calls": 1}
            if "high_slot_rollback" not in report:
                report["high_slot_rollback"] = check_high_slot_rollback(engine.runner, prompts[2:4])
                write_json(path, report)
                print("high slot rollback", report["high_slot_rollback"], flush=True)
            admissions.clear()
            launches.clear()
            counts["peak_live"] = 0
            from serving.runtime import TensorParallelRunner
            runner._run_batch = MethodType(TensorParallelRunner._run_batch, runner)
            try:
                ordinary = run(engine, prompts[:36], 32, 24, rolling=True, mixed=True)
                wait_retirement(runner)
            finally:
                runner._run_batch = native_batch
            admissions.clear()
            launches.clear()
            counts["peak_live"] = 0
            row = run(engine, prompts[:36], 32, 24, rolling=True, mixed=True)
            wait_retirement(engine.runner)
            assert row["outputs"] == ordinary["outputs"] and row["rng_hashes"] == ordinary["rng_hashes"]
            row["target_only_exact"] = True
            row.update(counts, reused_slots=len(admissions) - len(set(admissions)),
                       speculative_batch_sizes=dict(launches))
            assert row["stats"]["verify_calls"] and counts["peak_live"] == 32
            assert len([v for v in row["rng_hashes"] if v]) == 18 and row["reused_slots"] > 0
            report["mixed_smoke"] = row
            print("continuous sampled", counts["peak_live"], row["reused_slots"], dict(launches), flush=True)
    finally:
        engine.stop()
    report["complete"] = True
    write_json(path, report)


if __name__ == "__main__":
    main()
