"""Force canonical histories before checking the long-input greedy divergence."""

import hashlib

import torch

from serving.distributed import SamplingParams
from serving.runtime import TP_VOCAB
from serving.schedule import BatchSlot, RequestState

WATCHED = (6, 22)
OUTPUT_INDEX = {6: 19, 22: 14}


def fingerprint(value):
    return hashlib.sha256(value.contiguous().view(torch.uint8).numpy()).hexdigest()


def shape_probe(runner, prompts, oracle, watch, prefill_style, verification, projection_override=None):
    # Use real neighboring requests so the same row weights and page layouts
    # are exercised. All arms see the canonical continuation up to the probe.
    neighbors = tuple(i for i in range((watch // 8) * 8, (watch // 8 + 1) * 8) if i != watch)
    indices = (*neighbors, watch)
    inspected_output = OUTPUT_INDEX[watch]
    live = []
    calls = []
    worker = runner._worker_call
    stage = "prefill"

    def observe(method, *args, **kwargs):
        if method == "run" and args[0] is runner.programs["target"]:
            mode = int(args[-2])
            if projection_override is not None and stage == "probe" and mode == 6:
                mode = projection_override
                args = (*args[:-2], mode, args[-1])
            calls.append((stage, args[1].shape[-1], mode, int(args[-1])))
        return worker(method, *args, **kwargs)

    def target(requests, ids, positions, phase, snapshot=0):
        slots = [
            BatchSlot(request, tuple(tokens), position, phase,
                      phase == "prefill" and position + len(tokens) == len(request.prompt_ids))
            for request, tokens, position in zip(requests, ids, positions, strict=True)
        ]
        for slot in slots:
            runner._reserve(slot, slot.position + len(slot.token_ids))
        runner._execute("target", slots, ids, positions, snapshot_mode=snapshot)
        for slot in slots:
            pages = runner.requests[slot.request.request_id]["pages"]
            runner.cache.commit(pages, slot.position + len(slot.token_ids))

    def read_logits(seq, row):
        layout = runner._last_layout
        storage = runner.outputs[layout["output_key"]][1]
        row_index = seq * layout["logit_stride"] + row
        output = torch.empty((2, TP_VOCAB), dtype=torch.bfloat16)
        for rank, shard in enumerate(storage.shards):
            dst = output[rank]
            runner._worker_call("copy_from", dst.data_ptr(), shard.data_ptr, dst.nbytes,
                                src_offset=row_index * dst.nbytes, worker_id=rank)
        return output.flatten().float()

    def state_signature(request):
        slot = runner.requests[request.request_id]["slot"]
        parts = {}
        for storage, label in ((0, "conv"), (1, "gdn")):
            shape, dtype = runner.state_specs[storage]
            data = torch.empty((2, *shape[1:]), dtype=dtype)
            runner._state_copy(slot, storage, data, to_device=False)
            parts[label] = fingerprint(data)
        return parts

    def prefill_group(group, cap):
        offsets = [0] * len(group)
        while any(offset < len(request.prompt_ids) for request, offset in zip(group, offsets, strict=True)):
            pending, values, starts = [], [], []
            budget = runner.settings.max_num_batched_tokens
            for i, request in enumerate(group):
                offset = offsets[i]
                width = min(cap, budget, len(request.prompt_ids) - offset)
                if width:
                    pending.append(request)
                    values.append(request.prompt_ids[offset:offset+width])
                    starts.append(offset)
                    offsets[i] += width
                    budget -= width
            target(pending, values, starts, "prefill")

    runner._worker_call = observe
    try:
        for idx in indices:
            request = RequestState(list(prompts[idx]), 64, frozenset(),
                                   request_id=f"shape-probe-{idx}", sampling=SamplingParams())
            runner.admit(request)
            live.append(request)
        if prefill_style == "serial256":
            for request in live:
                prefill_group([request], 256)
        else:
            prefill_group(live, int(prefill_style.removeprefix("batched")))
        after_prefill = state_signature(live[-1])
        stage = "prefix"
        block_start = inspected_output - 1 if verification != "verify8" else inspected_output - 4
        for pos in range(block_start):
            # Keep the prefix byte-for-byte identical for projection/verification A/Bs.
            for idx, req in zip(indices,live,strict=True):
                target([req], [[oracle[idx][pos]]], [len(req.prompt_ids) + pos], "decode")
        before_probe = state_signature(live[-1])
        stage = "probe"
        if verification == "serial":
            group, refs, width, snapshot = live[-1:], indices[-1:], 1, 0
        elif verification == "batched":
            group, refs, width, snapshot = live, indices, 1, 0
        else:
            group, refs, width, snapshot = live, indices, 8, 2
        positions = [len(req.prompt_ids) + block_start for req in group]
        ids = [tokens[block_start:block_start+width] for tokens in (oracle[i] for i in refs)]
        target(group, ids, positions, "decode", snapshot=snapshot)
        logits = read_logits(len(group) - 1, inspected_output - block_start - 1)
        best = logits.topk(5)
        return dict(request=watch, output_index=inspected_output, prefill=prefill_style,
                    execution=verification, projection_override=projection_override,
                    argmax=int(logits.argmax()), predicted_ids=best.indices.tolist(),
                    scores=best.values.tolist(), tracked_logits={str(i): float(logits[i])
                               for i in {oracle[watch][inspected_output], 13, 321, 628, 668}},
                    logits_sha256=fingerprint(logits), after_prefill=after_prefill,
                    before_probe=before_probe, calls=calls)
    finally:
        runner._worker_call = worker
        for request in reversed(live):
            runner.release(request)


def compare(engine, prompts, references, report, save):
    reference = references[1, True]["outputs"]
    for watch in WATCHED:
        for prefill, phase, override in (
            ("serial256", "serial", None),
            ("serial256", "batched", None),
            ("serial256", "verify8", None),
            ("serial256", "verify8", 0),
            ("batched256", "serial", None),
            ("batched256", "verify8", None),
            ("batched128", "verify8", None),
        ):
            row = shape_probe(engine.runner, prompts[1:], reference, watch, prefill, phase, override)
            expected = reference[watch][OUTPUT_INDEX[watch]]
            row.update(canonical_token=expected, exact=row["argmax"] == expected)
            report["samples"].append(row)
            save()
            print("C8 forced prefix", watch, prefill, phase, override, expected, row["argmax"],
                  row["tracked_logits"], row["calls"][-1], flush=True)
