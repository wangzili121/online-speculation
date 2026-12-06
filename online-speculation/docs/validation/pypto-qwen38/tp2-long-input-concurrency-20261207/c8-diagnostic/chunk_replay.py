"""Replay the observed chunk boundaries with a single isolated request."""

import hashlib

from serving.distributed import SamplingParams
from serving.runtime import TP_VOCAB
from serving.schedule import BatchSlot, RequestState
import torch


PROBES = (
    (6, 19, (256, 255), (232, 256, 23)),
    (22, 14, (256, 256, 256, 128), (230, 256, 256, 154)),
)


def read_rank_logits(runner, row):
    layout = runner._last_layout
    storage = runner.outputs[layout["output_key"]][1]
    logits = torch.empty((2, TP_VOCAB), dtype=torch.bfloat16)
    for rank, shard in enumerate(storage.shards):
        dst = logits[rank]
        runner._worker_call("copy_from", dst.data_ptr(), shard.data_ptr, dst.nbytes,
                            src_offset=row * dst.nbytes, worker_id=rank)
    return logits.flatten()


def run_chunk_replay(runner, prompts, oracle):
    out = []
    for query, output_index, ordinary, shortened in PROBES:
        for name, widths in (("canonical", ordinary), ("observed_split", shortened)):
            prompt = prompts[query]
            assert sum(widths) == len(prompt)
            request = RequestState(prompt, 64, frozenset(), sampling=SamplingParams())
            runner.admit(request)
            try:
                record = runner.requests[request.request_id]
                query_start = 0
                for width in widths:
                    end = query_start + width
                    ids = tuple(prompt[query_start:end])
                    slot = BatchSlot(request, ids, query_start, "prefill", end == len(prompt))
                    runner._reserve(slot, end)
                    runner._execute("target", [slot], [ids], [query_start])
                    runner.cache.commit(record["pages"], end)
                    query_start = end
                prefill_state = {}
                for index, label in ((0, "conv"), (1, "gdn")):
                    shape, dtype = runner.state_specs[index]
                    host = torch.empty((2, *shape[1:]), dtype=dtype)
                    runner._state_copy(record["slot"], index, host, to_device=False)
                    prefill_state[label] = hashlib.sha256(host.view(torch.uint8).numpy()).hexdigest()
                for i in range(output_index):
                    # Prefill emits output 0. Input output i to predict i + 1.
                    position = len(prompt) + i
                    token = (oracle[query][i],)
                    slot = BatchSlot(request, token, position, "decode", False)
                    runner._reserve(slot, position + 1)
                    runner._execute("target", [slot], [token], [position])
                    runner.cache.commit(record["pages"], position + 1)
                logits = read_rank_logits(runner, 0)
                value, ids = logits.float().topk(4)
                item = dict(request=query, output_index=output_index, arm=name, widths=widths,
                            chosen=int(logits.argmax()), canonical_token=oracle[query][output_index],
                            fixture_tokens={str(i): float(logits[i]) for i in (13, 321, 628, 668)},
                            best_tokens=ids.tolist(), best_scores=value.tolist(),
                            logits_sha256=hashlib.sha256(logits.view(torch.uint8).numpy()).hexdigest(),
                            state_after_prefill=prefill_state)
                out.append(item)
                print("C8 replay chunk", query, name, widths, item["chosen"], item["fixture_tokens"], flush=True)
            finally:
                runner.release(request)
    return out
