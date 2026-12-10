"""Compare MTP3 and trained Orthrus depths on unmodified DeepSpec prompts."""

import argparse
from contextlib import nullcontext
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic_ns
from unittest.mock import patch

from serving.distributed import SamplingParams, ServingConfig
from serving.engine import InferenceEngine


def measured_request(engine, prompt, max_tokens, stages):
    before = engine.runner.spec_stats.copy()
    stages.clear()
    started = monotonic_ns()
    request = engine.submit_tokens(prompt, max_tokens, sampling=SamplingParams(temperature=0))
    while True:
        kind, payload = request.events.get(timeout=240)
        if kind == "done":
            break
        if kind in ("error", "cancelled"):
            raise RuntimeError(f"{kind}: {payload}") from engine.scheduler.error
    ended = monotonic_ns()
    tokens = list(request.generated)
    if not tokens or request.finish_reason not in ("stop", "length"):
        raise RuntimeError(f"Unexpected completion: {request.finish_reason}, {len(tokens)} tokens")
    stats = {name: value - before[name] for name, value in engine.runner.spec_stats.items()}
    return dict(wall_ns=ended - started, ttft_ns=request.token_times_ns[0] - started, outputs=tokens,
                finish=request.finish_reason, decode_rounds=len(stages["decode"]),
                decode_runner_ns=sum(stages["decode"]), prefill_runner_ns=sum(stages["prefill"]),
                prefill_verify_ns=sum(stages["prefill_verify"]), stats=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=(32, 48, 64))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--requests", type=int, choices=(2, 32), required=True)
    parser.add_argument("--max-new-tokens", type=int, choices=(64, 4096), required=True)
    args = parser.parse_args()
    data = Path("gsm8k.jsonl").read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    depth = args.depth
    config = ServingConfig.from_env()
    engine = InferenceEngine(config)
    prompts = []
    for row in rows[:33]:
        question, = row["turns"]
        encoded = engine.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=True, enable_thinking=True,
            add_generation_prompt=True)
        prompts.append(list(encoded["input_ids"] if hasattr(encoded, "keys") else encoded))
    output_limit = args.max_new_tokens
    suite, warmup = prompts[:args.requests], prompts[-1]
    if len(prompts) != 33 or max(map(len, prompts)) + output_limit > config.max_model_len:
        raise ValueError("The official prompts must fit unmodified with the full output budget")
    if len(config.devices) != 2 or config.max_num_seqs != 1 or config.async_scheduling or config.prefix_cache:
        raise ValueError("Expected single-request synchronous serving without prefix cache")

    report = dict(complete=False, mode="orthrus" if depth else "mtp3", depth=depth,
                  identity=dict(cards=os.environ["BENCH_PHYSICAL_DEVICES"],
                                machine=os.environ["BENCH_HOST"], image=os.environ["BENCH_IMAGE"],
                                head_model_index_sha256=sha256((config.model_root / "model.safetensors.index.json").read_bytes()).hexdigest(),
                                config_sha256=sha256((config.model_root / "config.json").read_bytes()).hexdigest(),
                                data_sha256=sha256(data).hexdigest(), requests=args.requests, tp=2,
                                prompts_sha256=sha256(json.dumps(suite).encode()).hexdigest(),
                                thinking=True, temperature=0, concurrency=1,
                                max_model_len=config.max_model_len, max_new_tokens=output_limit,
                                token_budget=config.max_num_batched_tokens,
                                prefill_cap=config.long_prefill_token_threshold),
                  serving_revision=os.environ["BENCH_SERVING_REVISION"], cases=[])
    if depth:
        report["head"] = str(config.orthrus_head)
        report["head_training_depth"] = 64
        report["draft_quartets"] = (list(range(0, 64, 4)) if depth == 64 else
                                     [*range(0, depth // 2, 4), *range(64 - depth // 2, 64, 4)])
        report["head_artifact"] = json.loads((config.orthrus_head / "conversion.json").read_text())
        report["mask_token_id"] = json.loads((config.orthrus_head / "manifest.json").read_text())["mask_token_id"]
        baseline = json.loads(Path("mtp3.json").read_text())
        if not baseline["complete"] or baseline["identity"] != report["identity"]:
            raise ValueError("Matched MTP3 report has a different benchmark identity")
    else:
        baseline = None

    def save():
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report) + "\n")
        temporary.replace(args.output)

    graph = nullcontext()
    runner = engine.runner
    if depth:
        from serving.orthrus import runner as orth
        if (config.draft_width, config.speculative_tokens, config.orthrus_verify_rows) != (8, 7, 8):
            raise ValueError("Expected K8 with seven candidates and eight verifier rows")
        options = {"timing_suffix_only": True}
        if depth < 64:
            options["timing_spread_only"] = True
        graph = patch.object(orth, "make_draft_program", partial(orth.make_draft_program, **options))
    elif config.speculative_tokens != 3:
        raise ValueError("Expected native MTP3")

    stages = {"decode": [], "prefill": [], "prefill_verify": []}
    stages = RequestStages(stages)
    original = runner.run_batch

    def timed(slots, **kwargs):
        slot, = slots
        started = monotonic_ns()
        before = runner.spec_stats["verify_ns"]
        result = original(slots, **kwargs)
        stages[slot.phase].append(monotonic_ns() - started)
        if slot.phase == "prefill":
            stages["prefill_verify"].append(runner.spec_stats["verify_ns"] - before)
        return result

    with graph:
        engine.start()
    try:
        with patch.object(runner, "run_batch", timed):
            measured_request(engine, warmup, 64, stages)
            for index, prompt in enumerate(suite):
                row = measured_request(engine, prompt, output_limit, stages)
                if depth and row["stats"]["rounds"] != row["stats"]["verify_calls"]:
                    raise ValueError("Expected one verifier call per draft round at K8")
                if baseline:
                    row["same_as_mtp3"] = row["outputs"] == baseline["cases"][index]["outputs"]
                report["cases"].append(row)
                save()
                print(f"{depth or 'MTP3'} {index + 1}/{len(suite)} output={len(row['outputs'])} "
                      f"finish={row['finish']} rounds={row['decode_rounds']} "
                      f"wall={row['wall_ns'] / 1e9:.3f}s match={row.get('same_as_mtp3')}", flush=True)
                if row.get("same_as_mtp3") is False:
                    raise ValueError(f"Request {index} diverged from MTP3. See the partial report.")
    finally:
        engine.stop()
    report["complete"] = True
    save()


class RequestStages(dict):
    def clear(self):
        for timings in self.values():
            timings.clear()


if __name__ == "__main__":
    main()
