"""Isolate multi-request verification and GDN rollback from serving schedules."""

import hashlib
from time import monotonic, sleep

import torch

from serving.distributed import SamplingParams
from serving.runtime import BLOCK_SIZE, TP_VOCAB
from serving.schedule import BatchSlot, RequestState


def verify_state(runner, prompt, tokens, *, wide_projections=False,
                 positions=(125, 127, 128, 253, 255, 383, 511, 765),
                 accepted=(1, 5, 7, 8, 3, 4, 6, 2)):
    width = 8
    vocabulary = 2 * TP_VOCAB
    assert len(prompt) >= max(positions) and len(tokens) >= width + 1

    def run(requests, values, starts, phase, snapshot=0):
        slots = [BatchSlot(request, tuple(ids), pos, phase, phase == "prefill")
                 for request, ids, pos in zip(requests, values, starts, strict=True)]
        for slot in slots:
            runner._reserve(slot, slot.position + len(slot.token_ids))
        runner._execute("target", slots, values, starts, snapshot_mode=snapshot)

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
            result[name] = hashlib.sha256(host.view(torch.uint8).numpy()).hexdigest()
        for index, name in ((2, "key"), (3, "value")):
            (layers, heads, pool, _, dimension), dtype = runner.state_specs[index]
            values = torch.empty((end - begin, dimension), dtype=dtype)
            digest = hashlib.sha256()
            for shard_rank, shard in enumerate(runner.resident[index].shards):
                for layer in range(layers):
                    for head in range(heads):
                        for row, position in zip(values, range(begin, end), strict=True):
                            block, tail = divmod(position, BLOCK_SIZE)
                            page = record["pages"].pages[block]
                            source = (((layer * heads + head) * pool + page) * BLOCK_SIZE + tail) * row.nbytes
                            runner._worker_call("copy_from", row.data_ptr(), shard.data_ptr, row.nbytes,
                                                src_offset=source, worker_id=shard_rank)
                        digest.update(values.view(torch.uint8).numpy())
            result[name] = digest.hexdigest()
        return result

    def replay(block):
        requests = []
        try:
            for position in positions:
                request = RequestState(list(prompt[:position]), width + 2, frozenset(),
                                       sampling=SamplingParams(temperature=1))
                runner.admit(request)
                requests.append(request)
                step = runner.settings.long_prefill_token_threshold
                for start in range(0, position, step):
                    end = min(position, start + step)
                    run([request], [list(prompt[start:end])], [start], "prefill")
                    commit(request, end)
            result = [{"rows": [], "state": {}, "next": None} for _ in requests]
            if block:
                run(requests, [list(tokens[:width])] * len(requests), positions, "decode", snapshot=2)
                for i in range(len(requests)):
                    result[i]["rows"] = list(logits(i, range(width)))
                runner.control_ids.fill_(-1)
                runner.control_values.fill_(-1)
                for i, (request, keep) in enumerate(zip(requests, accepted, strict=True)):
                    if keep < width:
                        runner.control_ids[:, i] = runner.requests[request.request_id]["slot"]
                        runner.control_values[:, i] = keep
                runner._worker_call("run", runner.orthrus_restore_wide, runner.control_ids, runner.control_values,
                                    *runner.resident[4:], *runner.resident[:2], len(requests), config=runner.runconfig)
                starts = [position + keep for position, keep in zip(positions, accepted, strict=True)]
                for i, (request, position, end) in enumerate(zip(requests, positions, starts, strict=True)):
                    commit(request, end)
                    result[i]["state"] = state(request, position, end)
                run(requests, [[tokens[keep]] for keep in accepted], starts, "decode")
                for i in range(len(requests)):
                    result[i]["next"] = logits(i, [0])[0]
            else:
                for step in range(width + 1):
                    starts = [position + step for position in positions]
                    run(requests, [[tokens[step]]] * len(requests), starts, "decode")
                    for i, (request, position, start, keep) in enumerate(zip(
                            requests, positions, starts, accepted, strict=True)):
                        end = start + 1
                        commit(request, end)
                        values = logits(i, [0])[0]
                        if step < width:
                            result[i]["rows"].append(values)
                        if step + 1 == keep:
                            result[i]["state"] = state(request, position, end)
                        if step == keep:
                            result[i]["next"] = values
            return result
        finally:
            for request in requests:
                runner.release(request)

    deadline = monotonic() + 10
    while runner.requests and monotonic() < deadline:
        sleep(0.01)
    if runner.requests:
        raise RuntimeError("Request slots did not retire before the state probe")

    old = getattr(runner, "_orthrus_wide_verify_projections", False)
    try:
        runner._orthrus_wide_verify_projections = wide_projections
        baseline, candidate = [replay(block) for block in (False, True)]
    finally:
        runner._orthrus_wide_verify_projections = old
    rows = []
    for position, keep, ref, actual in zip(positions, accepted, baseline, candidate, strict=True):
        a, b = torch.stack(ref["rows"]), torch.stack(actual["rows"])
        rows.append(dict(position=position, accepted=keep,
                         all_logits_exact=torch.equal(a, b),
                         max_logit_error=(a.float() - b.float()).abs().max().item(),
                         argmax_matches=torch.equal(a.argmax(-1), b.argmax(-1)),
                         sequential_top1=a.argmax(-1).tolist(), wide_top1=b.argmax(-1).tolist(),
                         state_equal={kind: value == actual["state"][kind] for kind, value in ref["state"].items()},
                         next_logits_exact=torch.equal(ref["next"], actual["next"])))
    return rows
