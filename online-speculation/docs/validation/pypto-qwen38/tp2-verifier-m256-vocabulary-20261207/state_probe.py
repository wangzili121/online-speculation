"""Verify GDN and KV rollback for high physical slots and compact snapshot rows."""

import hashlib
from time import monotonic, sleep

import torch

from serving.distributed import SamplingParams
from serving.runtime import BLOCK_SIZE, TP_VOCAB
from serving.schedule import BatchSlot, RequestState



def check_high_slot_rollback(runner, prompts):
    position = 255
    vocabulary = 2 * TP_VOCAB
    paired = False
    used = set()
    dispatch = runner._worker_call
    active_rows = 0

    def worker(method, *args, **kwargs):
        if method == "run" and args[0] is runner.programs["target"] and int(args[-1]) == 3:
            assert paired
            used.add(active_rows)
        return dispatch(method, *args, **kwargs)

    def run(requests, values, starts, phases, snapshot=0):
        nonlocal active_rows
        slots = [
            BatchSlot(request, tuple(ids), pos, phase, phase == "prefill")
            for request, ids, pos, phase in zip(requests, values, starts, phases, strict=True)
        ]
        for slot in slots:
            runner._reserve(slot, slot.position + len(slot.token_ids))
        active_rows = (sum(map(len, values)) + 15) // 16 * 16
        runner._worker_call = worker
        try:
            runner._execute("target", slots, values, starts, snapshot_mode=snapshot)
        finally:
            runner._worker_call = dispatch
            active_rows = 0

    def restore(requests, kept, wide):
        runner.control_ids.fill_(-1)
        runner.control_values.fill_(-1)
        for index, (request, count) in enumerate(zip(requests, kept, strict=True)):
            if count:
                runner.control_ids[:, index] = runner.requests[request.request_id]["slot"]
                runner.control_values[:, index] = count
        program = runner.orthrus_restore_wide if wide else runner.orthrus_restore
        runner._worker_call("run", program, runner.control_ids, runner.control_values,
                            *runner.resident[4:], *runner.resident[:2], len(requests),
                            config=runner.runconfig)

    def commit(request, end):
        runner.cache.commit(runner.requests[request.request_id]["pages"], end)

    def logits(index, offsets):
        layout = runner._last_layout
        store = runner.outputs[layout["output_key"]][1]
        logits_rows = torch.empty((len(offsets), vocabulary), dtype=torch.bfloat16)
        for dst, offset in zip(logits_rows, offsets, strict=True):
            source = index * layout["logit_stride"] + offset
            for rank, shard in enumerate(store.shards):
                target = dst[rank * TP_VOCAB:(rank + 1) * TP_VOCAB]
                runner._worker_call("copy_from", target.data_ptr(), shard.data_ptr, target.nbytes,
                                    src_offset=source * target.nbytes, worker_id=rank)
        return logits_rows

    def state(request, begin, end):
        record = runner.requests[request.request_id]
        slot = record["slot"]
        result = {}
        for index, name in enumerate(("conv", "gdn")):
            shape, dtype = runner.state_specs[index]
            host = torch.empty((2, *shape[1:]), dtype=dtype)
            runner._state_copy(slot, index, host, to_device=False)
            result[name] = [hashlib.sha256(host[:, layer].contiguous().view(torch.uint8).numpy()).hexdigest()
                            for layer in range(host.shape[1])]
        for index, name in ((2, "key"), (3, "value")):
            (layers, heads, pool, _, dimension), dtype = runner.state_specs[index]
            values = torch.empty((end - begin, dimension), dtype=dtype)
            layer_digests = [hashlib.sha256() for _ in range(layers - 1)]
            for shard_rank, shard in enumerate(runner.resident[index].shards):
                for layer, digest in enumerate(layer_digests):
                    for head in range(heads):
                        for row, position in zip(values, range(begin, end), strict=True):
                            block, tail = divmod(position, BLOCK_SIZE)
                            page = record["pages"].pages[block]
                            source = (((layer * heads + head) * pool + page) * BLOCK_SIZE + tail) * row.nbytes
                            runner._worker_call("copy_from", row.data_ptr(), shard.data_ptr, row.nbytes,
                                                src_offset=source, worker_id=shard_rank)
                        digest.update(values.view(torch.uint8).numpy())
            result[name] = [digest.hexdigest() for digest in layer_digests]
        return result


    def replay(width, use_snapshots):
        live = []
        try:
            by_slot = {}
            for index in range(32):
                request = RequestState([7], 32, frozenset(), request_id=f"probe-{index}",
                                       sampling=SamplingParams())
                runner.admit(request)
                live.append(request)
                by_slot[runner.requests[request.request_id]["slot"]] = request
            physical = list(range(31, 31 - len(prompts), -1))
            requests = [by_slot[slot] for slot in physical]
            for request, prompt in zip(requests, reversed(prompts), strict=True):
                request.prompt_ids[:] = prompt[:position]
            for start in range(0, position, 32):
                stop = min(start + 32, position)
                run(requests, [req.prompt_ids[start:stop] for req in requests],
                    [start] * len(requests), ["prefill"] * len(requests))
                for request in requests:
                    commit(request, stop)
            body = [list(prompt[position:position + width + 1]) for prompt in reversed(prompts)]
            assert all(len(row) == width + 1 for row in body)
            ids = [row[:width] for row in body]
            kept = [1 + (i * 3) % width for i in range(len(requests))]
            phases = ["decode"] * len(requests)
            if use_snapshots:
                snapshot = 2 if width == 8 else 1
                runner._orthrus_fuse_wide_target_top1 = paired
                run(requests, ids, [position] * len(requests), phases, snapshot=snapshot)
                decisions = runner._target_decisions(runner.target_decision_rows).view(torch.int32).clone()
                restore(requests, [n if n < width else 0 for n in kept], width == 8)
            else:
                for index, request in enumerate(requests):
                    for row in range(kept[index]):
                        run([request], [[ids[index][row]]], [position + row], ["decode"])
                        commit(request, position + row + 1)
            positions = [position + count for count in kept]
            for request, end in zip(requests, positions, strict=True):
                commit(request, end)
            signatures = [state(request, position, end)
                          for request, end in zip(requests, positions, strict=True)]
            next_ids = [[tokens[keep]] for tokens, keep in zip(body, kept, strict=True)]
            run(requests, next_ids, positions, phases)
            return physical, signatures, [logits(index, [0]) for index in range(len(requests))], decisions
        finally:
            for request in reversed(live):
                runner.release(request)

    deadline = monotonic() + 10
    while runner.requests and monotonic() < deadline:
        sleep(0.01)
    assert not runner.requests
    results = []
    for width in (8,):
        paired = False
        physical, reference, expected, expected_decisions = replay(width, True)
        paired = True
        tested, actual, observed, actual_decisions = replay(width, True)
        assert physical == tested
        equal = [{kind: value == right[kind] for kind, value in left.items()}
                 for left, right in zip(reference, actual, strict=True)]
        logits_exact = [torch.equal(left, right) for left, right in zip(expected, observed, strict=True)]
        assert used == {256}, used
        result = dict(width=width, slots=physical, used_rows=sorted(used), accepted_positions=[1, width],
                      state_exact=equal, next_logits_exact=logits_exact,
                      verifier_decisions_exact=torch.equal(expected_decisions, actual_decisions))
        if not result["verifier_decisions_exact"]:
            names = ("token", "score", "status")
            result["decision_differences"] = {
                name: int((expected_decisions[..., i] != actual_decisions[..., i]).count_nonzero())
                for i, name in enumerate(names)
            }
            result["first_different_rows"] = (
                (expected_decisions != actual_decisions).any(dim=-1).nonzero()[:12].tolist()
            )
        assert all(all(row.values()) for row in equal) and all(logits_exact) and result["verifier_decisions_exact"], result
        results.append(result)
    return results
