"""Separate query packing effects from the accumulated 32-request history."""
import hashlib
import json
import os
from pathlib import Path

import torch

from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
from serving.schedule import BatchSlot, RequestState


START = 334
ROWS = 8
KEEP = 3
FOCUS = 4
TOKENS = (10583, 1324)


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


def capture(runner, prefix, *, requests, span):
    live = []
    try:
        for index in range(requests):
            req = RequestState(list(prefix[:START + 1]) if index == 0 else [7], 80,
                               frozenset(), request_id=f"focus-{index}")
            runner.admit(req)
            live.append(req)
        req = live[0]

        def execute(positions, spans, *, verify=False, prefill=False):
            packed = [BatchSlot(request, tuple(ids), pos, "prefill" if prefill else "decode", False)
                      for request, ids, pos in zip(live, spans, positions)]
            for slot in packed:
                runner._reserve(slot, slot.position + len(slot.token_ids))
            runner._execute("target", packed, spans, positions, snapshot_mode=2 if verify else 0)

        def commit(positions):
            for request, pos in zip(live, positions, strict=True):
                runner.cache.commit(runner.requests[request.request_id]["pages"], pos)

        def state_hash():
            record = runner.requests[req.request_id]
            slot = record["slot"]
            digests = []
            for index in (0, 1):
                shape, dtype = runner.state_specs[index]
                cpu = torch.empty((2, *shape[1:]), dtype=dtype)
                runner._state_copy(slot, index, cpu, to_device=False)
                digests.append(hashlib.sha256(cpu.contiguous().view(torch.uint8).numpy()).hexdigest())
            return digests

        for pos in range(0, START, 64):
            stop = min(pos + 64, START)
            execute([pos], [prefix[pos:stop]], prefill=True)
            runner.cache.commit(runner.requests[req.request_id]["pages"], stop)
        initial = state_hash()
        if span == 1:
            for i in range(KEEP):
                positions = [START + i, *([i] * (requests - 1))]
                execute(positions, [[prefix[START + i]]] + [[7]] * (requests - 1))
                commit([pos + 1 for pos in positions])
            logit_row = 0
        else:
            execute([START, *([0] * (requests - 1))],
                    [prefix[START:START + ROWS]] + [[7] * ROWS] * (requests - 1), verify=True)
            logit_row = KEEP - 1
        storage = runner.outputs[runner._last_layout["output_key"]][1]
        logits = runner._read_sampling_logits(storage, logit_row, 1)[0].clone()
        decision = runner._compact_greedy(logit_row)

        if span == ROWS:
            runner.control_ids.fill_(-1)
            runner.control_values.fill_(-1)
            runner.control_ids[:, 0] = runner.requests[req.request_id]["slot"]
            runner.control_values[:, 0] = KEEP
            runner._worker_call("run", runner.orthrus_restore_wide, runner.control_ids, runner.control_values,
                                runner.resident[4], runner.resident[5], runner.resident[0], runner.resident[1],
                                requests, config=runner.runconfig)
            runner.cache.commit(runner.requests[req.request_id]["pages"], START + KEEP)
        return logits, {
            "requests": requests, "queries_per_request": span, "top1": decision,
            "top2_case_logits": [float(logits[i]) for i in TOKENS],
            "state_before": initial, "state_after": state_hash(),
            "physical_slot": runner.requests[req.request_id]["slot"],
        }
    finally:
        for req in reversed(live):
            runner.release(req)


def main():
    cfg = ServingConfig.from_env()
    engine = InferenceEngine(cfg)
    expected = json.loads(Path("ar-warm.json").read_text())
    expected = next(r["outputs"][FOCUS] for r in expected["samples"] if r["concurrency"] == 32)
    prefix = make_prompts(engine.tokenizer)[FOCUS] + expected
    assert expected[24] == TOKENS[0] and len(prefix) > START + ROWS
    engine.start()
    try:
        reference = None
        records = []
        for requests, span in ((1, 1), (32, 1), (1, 8), (8, 8)):
            logits, row = capture(engine.runner, prefix, requests=requests, span=span)
            if reference is None:
                reference = logits
            row["max_logit_error"] = float((logits.float() - reference.float()).abs().max())
            row["exact_logits"] = torch.equal(logits, reference)
            records.append(row)
            print("frozen same-prefix shape", row, flush=True)
        summary = {"complete": True, "cards": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                   "position": START + KEEP - 1, "top2_case_tokens": TOKENS, "comparisons": records}
        Path("orthrus-warm.json").write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
