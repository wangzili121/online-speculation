"""Check short-rowwise target verification through actual TP2 online updates."""

from collections import deque
import hashlib
import json

import torch
import os
from pathlib import Path
from time import monotonic, sleep, perf_counter_ns

from matched_compare import run, sha256, write_json
from serving.distributed import SamplingParams, ServingConfig
from serving.engine import InferenceEngine
from serving.orthrus.checkpoint import rank_weights


def main():
    config = ServingConfig.from_env()
    assert not (config.prefix_cache or config.async_scheduling) and config.orthrus_online_layers in (1, 4)
    engine = InferenceEngine(config)
    runner = engine.runner
    learner, native = runner.learner, runner._run_batch
    prefix = engine.tokenizer.encode(
        "Review the complete problem before writing your response. " * 38, add_special_tokens=False,
    )[:255]
    assert len(prefix) == 255
    questions = Path("gsm8k-heldout.json")
    prompts = []
    for text in json.loads(questions.read_text())[:2]:
        s = engine.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, enable_thinking=False, add_generation_prompt=True,
        )
        prompts.append(prefix + list(s["input_ids"] if hasattr(s, "keys") else s))
    length = max(map(len, prompts))
    for i, ids in enumerate(prompts):
        prompts[i] = ids[:255] + [prefix[-1]] * (length - len(ids)) + ids[255:]
    assert all(255 < len(ids) <= 512 - 32 for ids in prompts)
    output = Path(f"{os.environ.get('RUN_NAME', 'online-scheduler-parity')}.json")
    report = dict(complete=False, cards=os.environ["ASCEND_RT_VISIBLE_DEVICES"], layers=config.orthrus_online_layers,
                  inputs=list(map(len, prompts)), prefix_len=len(prefix), width=config.draft_width, limit=32,
                  model_index_sha256=sha256(config.model_root / "model.safetensors.index.json"),
                  head_manifest_sha256=sha256(config.orthrus_head / "manifest.json"), arms={})

    def retire():
        deadline = monotonic() + 5
        while monotonic() < deadline:
            if not runner.requests:
                return
            sleep(.005)
        raise RuntimeError("Request slots did not retire")

    def reset(slots, publish_outputs=None):
        runner._run_batch = native
        if learner.updated is learner.original:
            learner.updated = runner.suffix
        for rank in range(2):
            for bank, source in enumerate(rank_weights(config.orthrus_head / f"rank{rank}.safetensors")):
                if bank in learner.publish_banks:
                    host = learner.packed[bank][rank]
                    host.copy_(source)
                    target = learner.original[bank].shards[rank]
                    runner._worker_call("copy_to", target.data_ptr, host.data_ptr(), host.nbytes, worker_id=rank)
        learner.restore()
        learner.records = deque(maxlen=64)
        return native(slots, publish_outputs)

    def measure(label, *, rowwise, batch):
        retire()
        runner._rowwise_short_verifier = rowwise
        runner.learner = None
        runner._run_batch = reset
        run(engine, [prefix], 1, 4)
        retire()
        runner.learner = learner
        rows, rng = [], []
        before = runner.spec_stats.copy()
        started = perf_counter_ns()
        for i in range(4):
            requests = [
                engine.submit_tokens(ids, 32, ignore_eos=True,
                                     sampling=SamplingParams(temperature=temperature, top_k=8, seed=121 + i))
                for ids, temperature in zip(prompts[:batch], (0, 1)[:batch], strict=True)
            ]
            for request in requests:
                while True:
                    name, value = request.events.get(timeout=120)
                    if name == "done":
                        break
                    if name in ("error", "cancelled"):
                        raise RuntimeError((name, value)) from scheduler.error
                assert len(request.generated) == 32
                rows.append(list(request.generated))
                if request.sampling.temperature:
                    rng.append(hashlib.sha256(request.generator.get_state().numpy().tobytes()).hexdigest())
            retire()
        stats = {key: value - before[key] for key, value in runner.spec_stats.items()}
        assert stats["updates"] > 0 and stats["publications"] > 0
        elapsed = (perf_counter_ns() - started) * 1e-9
        arm = dict(outputs=rows, rng=rng, stats=stats, updates=list(learner.records),
                   seconds=elapsed, tok_s=sum(map(len, rows)) / elapsed)
        def read_shards(slots, publish_outputs=None):
            runner._run_batch = native
            hashes = {}
            for bank in sorted(learner.publish_banks):
                for rank, shard in enumerate(runner.suffix[bank].shards):
                    host = learner.packed[bank][rank]
                    runner._worker_call("copy_from", host.data_ptr(), shard.data_ptr, host.nbytes, worker_id=rank)
                    hashes[f"{bank}.{rank}"] = hashlib.sha256(host.view(torch.uint8).numpy().tobytes()).hexdigest()
            arm["head_shards"] = hashes
            return native(slots, publish_outputs)

        runner.learner = None
        runner._run_batch = read_shards
        run(engine, [prefix], 1, 1)
        retire()
        runner.learner = learner
        report["arms"][label] = arm
        write_json(output, report)
        print(label, stats["updates"], stats["publications"], arm["tok_s"], flush=True)
        return arm

    engine.start()
    try:
        for batch, choices in ((1, (False, True)), (2, (True, False))):
            pair = {}
            for rowwise in choices:
                pair[rowwise] = measure(f"B{batch}/rowwise-{int(rowwise)}", rowwise=rowwise, batch=batch)
            left, right = pair[False], pair[True]
            for key in ("outputs", "rng", "head_shards"):
                assert left[key] == right[key], (batch, key)
            for key in left["stats"]:
                if not key.endswith("_ns"):
                    assert left["stats"][key] == right["stats"][key], (batch, key)
            for before, after in zip(left["updates"], right["updates"], strict=True):
                for key, value in before.items():
                    if not key.endswith("_ns"):
                        assert value == after[key], (batch, key)
        report["complete"] = True
    finally:
        runner.learner = learner
        engine.stop()
        report["shutdown"] = True
        write_json(output, report)


if __name__ == "__main__":
    main()
