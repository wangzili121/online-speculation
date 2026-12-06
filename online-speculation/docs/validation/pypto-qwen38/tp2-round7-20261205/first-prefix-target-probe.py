"""Capture target decisions only on an identical generated prefix."""
import torch


def attach(runner, prompts, reference, trace):
    index_by_prompt = {tuple(ids): index for index, ids in enumerate(prompts)}
    original_execute = runner._execute
    original_distribution = runner._distribution
    last_target = None

    def execute(kind, slots, sequences, positions, *args, **kwargs):
        nonlocal last_target
        result = original_execute(kind, slots, sequences, positions, *args, **kwargs)
        if kind == "target":
            last_target = (slots, sequences, positions, kwargs.get("snapshot_mode", 0))
        return result

    def distribution(batch, index, row, request, **kwargs):
        actual = original_distribution(batch, index, row, request, **kwargs)
        if not isinstance(actual, int) or last_target is None:
            return actual
        slots, sequences, positions, snapshot = last_target
        if slots[index].request is not request:
            return actual
        request_index = index_by_prompt.get(tuple(request.prompt_ids))
        if request_index is None:
            return actual
        expected = reference[request_index]
        pos = positions[index]
        token_index = pos + row + 1 - len(request.prompt_ids)
        if not 0 <= token_index < len(expected):
            return actual
        focus = request_index == 4 and token_index == 24
        expected_token = expected[token_index]
        if len(trace) >= 8 or (not focus and actual == expected_token):
            return actual
        history = request.prompt_ids + expected
        prior = max(0, pos + 1 - len(request.prompt_ids))
        previous = request.generated[:prior]
        if tuple(sequences[index][:row + 1]) != tuple(history[pos:pos + row + 1]):
            return actual
        if list(previous) != expected[:len(previous)]:
            return actual
        storage = runner.outputs[runner._last_layout["output_key"]][1]
        stride = runner._last_layout["logit_stride"]
        count = runner._last_layout["counts"][index]
        logits_row = stride * index + row - max(0, count - stride)
        logits = runner._read_sampling_logits(storage, logits_row, 1).float()[0]
        top = torch.topk(logits, 8)
        entry = {
            "request_index": request_index, "token_index": token_index,
            "expected": expected_token, "actual": actual, "expected_logit": float(logits[expected_token]),
            "actual_logit": float(logits[actual]), "top_tokens": top.indices.tolist(),
            "top_logits": top.values.tolist(), "shape": runner._last_layout["key"],
            "snapshot_mode": snapshot, "group_live": len(slots), "position": pos,
            "row": row, "query": list(sequences[index]), "physical_slot": runner.requests[request.request_id]["slot"],
        }
        trace.append(entry)
        print("first-prefix target probe", entry, flush=True)
        return actual

    runner._execute = execute
    runner._distribution = distribution

    def restore():
        runner._execute = original_execute
        runner._distribution = original_distribution

    return restore
