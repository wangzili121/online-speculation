"""Recheck the historical 128-token prefill crossover on the release."""

import hashlib
import json
import os
from pathlib import Path
import sys

from benchmark_helpers import first_difference, run, sha256, write_json
from compare_native import wait_retirement
from matched_matrix import REPLAY, echo_draft
from phase_profile import instrument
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
    mode = sys.argv[1]
    source = Path("release-sha" if mode == "orthrus" else "native-sha").read_text().strip()
    config = ServingConfig.from_env()
    assert config.max_num_seqs == 8 and config.long_prefill_token_threshold == 128
    assert config.max_model_len == 1024 and config.max_num_batched_tokens == 1024
    engine = InferenceEngine(config)
    warm, prompts, limits = workload(engine.tokenizer)
    path = Path(f"{mode}-prefill128.json")
    report = {
        "source": source, "mode": mode, "samples": [], "complete": False,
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
    ar_path = Path("ar-prefill128.json")
    if mode == "ar":
        canonical = None
    else:
        ar = json.loads(ar_path.read_text())
        assert ar["complete"] and ar["identity"] == report["identity"]
        canonical = ar["samples"][0]["outputs"]
    if mode == "orthrus":
        mtp = json.loads(Path("mtp3-prefill128.json").read_text())
        assert mtp["complete"] and mtp["identity"] == report["identity"]
        report["head_manifest"] = sha256(config.orthrus_head / "manifest.json")
        report["mtp3"] = {k: mtp["samples"][0][k] for k in ("tok_s", "first_difference")}

    engine.start()
    runner = engine.runner
    target, _, decisions = instrument(runner, mode)
    propose = runner._propose if mode == "orthrus" else None
    try:
        run(engine, [warm] * 8, 8, 16)
        wait_retirement(runner)
        arms = {"ar": (("serial", 1), ("rolling", 8)), "mtp3": (("rolling", 8),),
                "orthrus": (("real", 8), ("near", 8), ("high", 8))}[mode]
        for label, concurrency in arms:
            if label in ("near", "high"):
                runner._propose = echo_draft(runner, prompts, canonical, REPLAY[label])
            target.clear()
            decisions.clear()
            row = run(engine, prompts, concurrency, limits, rolling=True)
            wait_retirement(runner)
            if mode == "ar" and canonical is None:
                canonical = row["outputs"]
            difference = first_difference(canonical, row["outputs"])
            row.update(arm=label, first_difference=difference,
                       target_routes={f"top1_{fuse}_projection_{projection}": count
                                      for (fuse, projection), count in decisions.items()},
                       target_shapes=[dict(path=key[0], prefill_requests=key[1], prefill_rows=key[2],
                                           decode_requests=key[3], decode_rows=key[4], shape=key[5],
                                           calls=value[0], total_ns=value[1], worker_ns=value[2])
                                      for key, value in sorted(target.items())])
            stats = row["stats"]
            if stats.get("rounds"):
                row["accepted_per_round"] = stats["accepted"] / stats["rounds"]
            report["samples"].append(row)
            write_json(path, report)
            print("Prefill128", mode, label, row["tok_s"], difference, flush=True)
    finally:
        if propose is not None:
            runner._propose = propose
        engine.stop()
    report["complete"] = True
    write_json(path, report)
