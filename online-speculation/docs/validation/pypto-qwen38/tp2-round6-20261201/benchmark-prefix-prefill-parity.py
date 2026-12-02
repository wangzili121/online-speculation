"""Separate prefix KV/GDN copy parity from target prefill segmentation."""

import hashlib
import json
import os
from pathlib import Path

from parity_common import ProbeRunner, compare
from serving.distributed import SamplingParams, ServingConfig
from serving.schedule import BatchSlot, RequestState
from transformers import AutoTokenizer


def main():
    config = ServingConfig.from_env()
    assert config.prefix_cache and config.max_model_len == 512 and config.mtp_tokens == 0
    tokenizer = AutoTokenizer.from_pretrained(config.model_root, local_files_only=True)
    prompt = tokenizer.encode("Review the complete problem before writing your response. " * 38,
                              add_special_tokens=False)
    prefix = prompt[:255]
    questions = Path("gsm8k-heldout.json")
    tokens = []
    for question in json.loads(questions.read_text())[:2]:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=True, add_generation_prompt=True,
            enable_thinking=False)
        ids = list(prompt["input_ids"] if hasattr(prompt, "keys") else prompt)
        tokens.append(prefix + [prefix[-1]] * (58 - len(ids)) + ids)
    assert list(map(len, tokens)) == [313, 313]
    runner = ProbeRunner(config)
    history_indices = [0, 126, 127, 128, 253, 254]

    def step(requests, start, end, *, check_copy=False, publish=False):
        ids = [request.prompt_ids[start:end] for request in requests]
        slots = [BatchSlot(req, tuple(row), start, "prefill", end == len(req.prompt_ids))
                 for req, row in zip(requests, ids, strict=True)]
        for slot in slots:
            runner._reserve(slot, end)
        after_cow = [runner.hashes(req, history_indices) for req in requests] if check_copy else None
        _, hidden = runner._execute("target", slots, ids, [start] * len(slots))
        for index, slot in enumerate(slots):
            pages = runner.requests[slot.request.request_id]["pages"]
            runner.cache.commit(pages, end)
            if publish:
                runner._store_prefix(slot, hidden[index])
        stride = runner._last_layout["logit_stride"]
        final_row = min(end - start, stride) - 1
        logits = [runner.logits(req, final_row, i) for i, req in enumerate(requests)] if end == 313 else []
        return logits, after_cow

    def admit(ids, offset):
        request = RequestState(ids, 32, frozenset(), sampling=SamplingParams(temperature=1))
        assert runner.admit(request) == offset
        return request

    def run(prompts, *, cut, cached):
        requests = []
        try:
            for ids in prompts:
                request = admit(ids, cut if cached else 0)
                requests.append(request)
                if not cached:
                    step([request], 0, 128)
                    step([request], 128, cut)
            boundary = [runner.hashes(req, history_indices) for req in requests]
            logits, after_cow = step(requests, cut, 313, check_copy=cached)
            state = [runner.hashes(req, history_indices + [255, 256, 312]) for req in requests]
            return dict(boundary=boundary, after_cow=after_cow, logits=logits, state=state)
        finally:
            for request in requests:
                runner.release(request)

    report = dict(complete=False, physical_cards=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                  context=config.max_model_len, model_config_sha256=hashlib.sha256(
                      (config.model_root / "config.json").read_bytes()).hexdigest(),
                  input_lengths=list(map(len, tokens)), full=[128, 128, 57], aligned=[128, 127, 58],
                  logit_layout="compact-tail", batches={})
    runner.start()
    try:
        for batch in (1, 2):
            runner.allow_prefix_hits = False
            while runner.cache.prefixes:
                runner.cache._evict_oldest()
            ordinary = run(tokens[:batch], cut=256, cached=False)
            aligned = run(tokens[:batch], cut=255, cached=False)
            seed = admit(prefix, 0)
            try:
                step([seed], 0, 128)
                step([seed], 128, 255, publish=True)
                seed_hash = runner.hashes(seed, history_indices)
            finally:
                runner.release(seed)
            runner.allow_prefix_hits = True
            cached = run(tokens[:batch], cut=255, cached=True)
            def compare_batch(left, right):
                return [compare(a, b) for a, b in zip(left["logits"], right["logits"], strict=True)]
            row = dict(
                cached_boundary_equals_seed=[r == seed_hash for r in cached["boundary"]],
                cow_preserves_boundary=cached["after_cow"] == cached["boundary"],
                aligned_boundary_equals_seed=[r == seed_hash for r in aligned["boundary"]],
                aligned_logits=compare_batch(aligned, cached),
                canonical_logits=compare_batch(ordinary, cached),
                aligned_state_exact=[a == b for a, b in zip(aligned["state"], cached["state"], strict=True)],
                canonical_state_exact=[a == b for a, b in zip(ordinary["state"], cached["state"], strict=True)],
                prefix_capacity=runner._prefix_device_capacity,
            )
            report["batches"][batch] = row
            print(batch, row, flush=True)
    finally:
        runner.close()
    report["complete"] = True
    Path("parity-results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
