"""Compare paired FFN policies in one worker on staggered C32 refill."""

from collections import Counter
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
from serving.orthrus.runner import OrthrusRunner


OUTPUT_LIMITS = (33, 96, 47, 123, 63, 78, 41, 112)
INPUT_LENGTHS = (251, 367, 509, 271, 413, 311, 455, 297)
REQUESTS = 64


def workload(tokenizer):
    questions = json.loads(Path("gsm8k-flow.json").read_text())
    background = tokenizer.encode(
        ("Earlier examples for context only.\n" + "\n".join(questions[:12]) + "\n") * 2,
        add_special_tokens=False)
    marker = "QWEN_BENCHMARK_BACKGROUND_SLOT_12"
    prompts = []
    for index in range(REQUESTS):
        text = f"{marker}\n\nProblem {index + 1}. Solve this problem only.\n{questions[index % len(questions)]}"
        message = [{"role": "user", "content": text}]
        rendered = tokenizer.apply_chat_template(message, tokenize=False, enable_thinking=False,
                                                 add_generation_prompt=True)
        start, end = (tokenizer.encode(part, add_special_tokens=False) for part in rendered.split(marker))
        length = INPUT_LENGTHS[index % len(INPUT_LENGTHS)]
        padding = length - len(start) - len(end)
        assert 0 <= padding <= len(background)
        prompts.append(start + background[:padding] + end)
    limits = [OUTPUT_LIMITS[(index * 3 + index // 8) % len(OUTPUT_LIMITS)] for index in range(REQUESTS)]
    assert len({tuple(prompt) for prompt in prompts}) == REQUESTS
    return prompts, limits


def main():
    mode = sys.argv[1]
    source = Path("release-sha" if mode == "orthrus" else "native-sha").read_text().strip()
    config = ServingConfig.from_env()
    assert config.max_num_seqs == 32 and config.long_prefill_token_threshold == 32
    assert config.max_model_len == config.max_num_batched_tokens == 1024
    engine = InferenceEngine(config)
    prompts, limits = workload(engine.tokenizer)
    path = Path(f"{mode}-staggered.json")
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
    ar_path = Path("ar-staggered.json")
    if mode == "ar":
        canonical = None
    else:
        ar = json.loads(ar_path.read_text())
        assert ar["complete"] and ar["identity"] == report["identity"]
        canonical = ar["samples"][0]["outputs"]
    if mode == "orthrus":
        mtp = json.loads(Path("mtp3-staggered.json").read_text())
        assert mtp["complete"] and mtp["identity"] == report["identity"]
        report["head_manifest"] = sha256(config.orthrus_head / "manifest.json")
        report["mtp3"] = {k: mtp["samples"][0][k] for k in ("tok_s", "first_difference")}

    engine.start()
    runner = engine.runner
    target, _, decisions = instrument(runner, mode)
    propose = runner._propose
    worker_call = runner._worker_call
    paired_by_rows = Counter()

    def trace_paired(method, *args, **kwargs):
        if method == "run" and args[0] is runner.programs.get("target") and int(args[-2]) == 14:
            paired_by_rows[args[1].shape[-1]] += 1
        return worker_call(method, *args, **kwargs)

    runner._worker_call = trace_paired
    try:
        for wide in (False, True):
            runner._orthrus_pair_mixed_ffn_wide = wide
            run(engine, prompts[:32], 32, 12, rolling=True)
            wait_retirement(runner)
        for label, wide in (("near", False), ("near", True), ("real", True), ("real", False)):
            runner._orthrus_pair_mixed_ffn_wide = wide
            runner._propose = echo_draft(runner, prompts, canonical, REPLAY["near"]) if label == "near" else propose
            target.clear()
            decisions.clear()
            paired_by_rows.clear()
            row = run(engine, prompts, 32, limits, rolling=True)
            wait_retirement(runner)
            difference = first_difference(canonical, row.pop("outputs"))
            row.update(arm=label, wide=wide, first_difference=difference, paired_by_rows=dict(paired_by_rows),
                       target_routes={f"top1_{fuse}_projection_{projection}": count
                                      for (fuse, projection), count in decisions.items()},
                       target_shapes=[dict(path=key[0], prefill_requests=key[1], prefill_rows=key[2],
                                           decode_requests=key[3], decode_rows=key[4], shape=key[5],
                                           calls=value[0], total_ns=value[1], worker_ns=value[2])
                                      for key, value in sorted(target.items())])
            stats = row["stats"]
            row["accepted_per_round"] = stats["accepted"] / stats["rounds"]
            report["samples"].append(row)
            write_json(path, report)
            print("Ragged FFN refill", label, wide, row["tok_s"], difference, dict(paired_by_rows), flush=True)
            assert difference is None
            assert any(rows % 256 != 16 for rows in paired_by_rows) == wide
        runner._propose = propose
        sampled = []
        for wide in (False, True):
            runner._orthrus_pair_mixed_ffn_wide = wide
            result = run(engine, prompts, 32, 24, rolling=True, mixed=True)
            wait_retirement(runner)
            sampled.append((result["outputs"], result["rng_hashes"]))
        report["mixed_outputs_and_rng_exact"] = sampled[0] == sampled[1]
        write_json(path, report)
        assert report["mixed_outputs_and_rng_exact"]
    finally:
        runner._propose = propose
        engine.stop()
    report["complete"] = True
    write_json(path, report)
