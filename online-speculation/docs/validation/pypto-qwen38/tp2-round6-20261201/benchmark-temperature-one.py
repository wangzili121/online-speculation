"""Measure TP2 native sampling under fixed seeds and identical request budgets."""

import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns

from serving.distributed import SamplingParams, ServingConfig
from serving.engine import InferenceEngine


OUTPUT = 64
TEMPERATURE = 1
TOP_K = 8
VOCAB = 248320
SEED = 772901


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run(engine, prompts, concurrency, limit):
    runner = engine.runner
    before = runner.spec_stats.copy()
    results = []
    rng_states = []
    started = monotonic_ns()
    for start in range(0, len(prompts), concurrency):
        requests = [engine.submit_tokens(
            tokens, limit, sampling=SamplingParams(temperature=TEMPERATURE, top_k=TOP_K, seed=SEED + start + i),
            ignore_eos=True) for i, tokens in enumerate(prompts[start:start + concurrency])]
        for request in requests:
            while True:
                event, message = request.events.get(timeout=120)
                if event == "done":
                    break
                if event in ("error", "cancelled"):
                    raise RuntimeError((event, message)) from engine.scheduler.error
            assert len(request.generated) == limit
            assert all(0 <= token < VOCAB for token in request.generated)
            results.append(list(request.generated))
            rng_states.append(hashlib.sha256(request.generator.get_state().numpy().tobytes()).hexdigest())
    elapsed = (monotonic_ns() - started) * 1e-9
    return dict(concurrency=concurrency, seconds=elapsed, tok_s=len(results) * limit / elapsed,
                outputs=results, rng_states=rng_states,
                stats={key: count - before[key] for key, count in runner.spec_stats.items()})


def main():
    phase = sys.argv[1]
    config = ServingConfig.from_env()
    engine = InferenceEngine(config)
    dataset = Path("gsm8k-heldout.json")
    questions = json.loads(dataset.read_text())[:13]
    prompts = [engine.tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True, enable_thinking=False,
        add_generation_prompt=True) for text in questions]
    prompts = [x["input_ids"] if hasattr(x, "keys") else x for x in prompts]
    assert len(prompts) == 13 and max(map(len, prompts)) + OUTPUT <= config.max_model_len
    report = dict(phase=phase, release=Path("code-sha").read_text().strip(),
                  host=os.environ["BENCHMARK_NODE"], cards=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                  model_config_sha256=sha256(config.model_root / "config.json"),
                  model_index_sha256=sha256(config.model_root / "model.safetensors.index.json"),
                  dataset_sha256=sha256(dataset), input_lengths=list(map(len, prompts[1:])),
                  context=config.max_model_len, max_num_seqs=config.max_num_seqs,
                  max_num_batched_tokens=config.max_num_batched_tokens, tp=2, tokens_per_request=OUTPUT,
                  temperature=TEMPERATURE, top_k=TOP_K, base_seed=SEED, ignore_eos=True, samples=[])

    def save():
        write_json(Path(f"{phase}.json"), report)

    launch_identity = tuple(key for key in report if key not in ("phase", "samples"))
    if phase != "ar":
        reference = json.loads(Path("ar.json").read_text())
        assert reference["complete"] and all(reference[k] == report[k] for k in launch_identity)
    if phase.startswith("orth"):
        report["head_manifest_sha256"] = sha256(config.orthrus_head / "manifest.json")
    engine.start()
    try:
        for batch in (1, 2):
            a = run(engine, [prompts[0]] * batch, batch, 16)
            b = run(engine, [prompts[0]] * batch, batch, 16)
            assert a["outputs"] == b["outputs"] and a["rng_states"] == b["rng_states"], (phase, batch)
            row = run(engine, prompts[1:], batch, OUTPUT)
            report["samples"].append(dict(
                fixed_seed_repeat_exact=True, candidates=config.speculative_tokens,
                width=config.draft_width if phase.startswith("orth") else 0,
                verify_rows_sampled=4 if phase.startswith("orth") else None, **row))
            save()
            print(phase, batch, round(row["tok_s"], 2), flush=True)
    finally:
        engine.stop()
    report["complete"] = True
    save()


if __name__ == "__main__":
    main()
