"""Measure the paired FFN candidate in actual C8 mixed serving."""

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
from time import monotonic_ns

from benchmark_helpers import first_difference, run, sha256, write_json
from compare_native import wait_retirement
from matched_matrix import REPLAY, echo_draft
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine


INPUT_LENGTHS = (768, *((511, 768, 895, 512, 896, 767) * 4))


def workload(tokenizer):
    questions = json.loads(Path("gsm8k-flow.json").read_text())
    held_out = json.loads(Path("gsm8k-heldout.json").read_text())
    assert len(questions) == len(INPUT_LENGTHS) and not set(questions) & set(held_out)
    example_history = "Previous practice questions, for background only.\n" + "\n".join(held_out[:13])
    background = tokenizer.encode(example_history + "\n" + example_history, add_special_tokens=False)
    marker = "QWEN_BENCHMARK_BACKGROUND_SLOT_12"
    prompts = []
    for length, question in zip(INPUT_LENGTHS, questions, strict=True):
        text = f"{marker}\n\nNow solve only the following problem.\n{question}"
        message = [{"role": "user", "content": text}]
        rendered = tokenizer.apply_chat_template(message, tokenize=False, enable_thinking=False,
                                                 add_generation_prompt=True)
        start, end = (tokenizer.encode(part, add_special_tokens=False) for part in rendered.split(marker))
        padding = length - len(start) - len(end)
        assert 0 <= padding <= len(background)
        prompts.append(start + background[:padding] + end)
    expected = json.loads(Path("historical.json").read_text())["prompt_ids_sha256"]
    assert hashlib.sha256(json.dumps(prompts).encode()).hexdigest() == expected
    assert len({tuple(p) for p in prompts[1:]}) == len(prompts) - 1
    return prompts[0], prompts[1:], [64] * (len(prompts) - 1)


def main():
    source = Path("release-sha").read_text().strip()
    config = ServingConfig.from_env()
    assert config.max_num_seqs == 8 and config.long_prefill_token_threshold == 256
    assert config.max_model_len == config.max_num_batched_tokens == 1024
    engine = InferenceEngine(config)
    _, prompts, limits = workload(engine.tokenizer)
    path = Path("orthrus-mixed-ffn.json")
    report = {
        "source": source, "samples": [], "complete": False,
        "identity": {
            "host": os.environ["BENCHMARK_NODE"], "cards": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            "config": sha256(config.model_root / "config.json"),
            "weights_index": sha256(config.model_root / "model.safetensors.index.json"),
            "workload": hashlib.sha256(json.dumps([prompts, limits]).encode()).hexdigest(),
            "context": config.max_model_len, "budget": config.max_num_batched_tokens,
            "prefill_cap": config.long_prefill_token_threshold, "capacity": config.max_num_seqs,
        },
        "input_lengths": list(map(len, prompts)), "output_lengths": limits,
    }
    ar = json.loads(Path("ar.json").read_text())
    assert ar["complete"] and ar["model_config_sha256"] == report["identity"]["config"]
    assert ar["model_index_sha256"] == report["identity"]["weights_index"]
    canonical = next(s["outputs"] for s in ar["samples"] if s["concurrency"] == 1)
    report["head_manifest"] = sha256(config.orthrus_head / "manifest.json")

    engine.start()
    runner = engine.runner
    propose, execute, worker = runner._propose, runner._execute, runner._worker_call
    routes = defaultdict(lambda: [0, 0])
    phase = None

    def observe(kind, slots, spans, positions, previous=None, snapshot_mode=0, fused=False):
        nonlocal phase
        if kind == "target":
            prefill = sum(slot.phase == "prefill" for slot in slots)
            phase = ("mixed" if prefill < len(slots) else "prefill") if prefill else (
                "verify" if snapshot_mode else "decode")
        try:
            return execute(kind, slots, spans, positions, previous, snapshot_mode, fused)
        finally:
            phase = None

    def trace(method, *args, **options):
        if method != "run" or phase is None or args[0] is not runner.programs["target"]:
            return worker(method, *args, **options)
        key = (phase, args[1].shape[-1], int(args[-2]))
        begin = monotonic_ns()
        result = worker(method, *args, **options)
        routes[key][0] += 1
        routes[key][1] += monotonic_ns() - begin
        return result

    runner._execute, runner._worker_call = observe, trace
    try:
        for enabled in (False, True):
            runner._orthrus_pair_mixed_prefill_ffn = enabled
            run(engine, prompts[:8], 8, 16)
            wait_retirement(runner)
        for label, enabled in (("near", False), ("near", True), ("real", True), ("real", False)):
            runner._orthrus_pair_mixed_prefill_ffn = enabled
            runner._propose = echo_draft(runner, prompts, canonical, REPLAY["near"]) if label == "near" else propose
            routes.clear()
            row = run(engine, prompts, 8, limits, rolling=True)
            wait_retirement(runner)
            difference = first_difference(canonical, row.pop("outputs"))
            row.update(arm=label, paired=enabled, first_difference=difference,
                       routes=[dict(phase=key[0], rows=key[1], projection=key[2],
                                    calls=value[0], worker_ns=value[1])
                               for key, value in sorted(routes.items())])
            stats = row["stats"]
            row["accepted_per_round"] = stats["accepted"] / stats["rounds"]
            report["samples"].append(row)
            write_json(path, report)
            print("Mixed FFN serving", label, enabled, row["tok_s"], difference, flush=True)
            paired_calls = sum(value[0] for key, value in routes.items() if key[-1] == 14)
            assert difference is None and bool(paired_calls) == enabled, row
        sampled = []
        for enabled in (False, True):
            runner._orthrus_pair_mixed_prefill_ffn = enabled
            row = run(engine, prompts[:8], 8, 24, rolling=True, mixed=True)
            wait_retirement(runner)
            sampled.append((row["outputs"], row["rng_hashes"]))
        report["mixed_sampling_and_rng_exact"] = sampled[0] == sampled[1]
        assert report["mixed_sampling_and_rng_exact"]
    finally:
        runner._propose = propose
        engine.stop()
    report["complete"] = True
    write_json(path, report)
