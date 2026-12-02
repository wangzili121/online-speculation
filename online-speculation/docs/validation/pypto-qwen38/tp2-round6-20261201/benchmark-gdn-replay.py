"""Benchmark verified target work and GDN rollback separately on matched layouts."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns

from parity_common import ProbeRunner, compare
from serving.distributed import SamplingParams, ServingConfig
from serving.schedule import BatchSlot, RequestState
from transformers import AutoTokenizer


def main():
    config = ServingConfig.from_env()
    tokenizer = AutoTokenizer.from_pretrained(config.model_root, local_files_only=True)
    prompt = tokenizer.encode("Return only valid JSON and preserve the order of its keys. " * 96,
                              add_special_tokens=False)
    tokens = tokenizer.encode('\n{"name": "Alice", "age": 32, "country": "Australia"}' * 4, add_special_tokens=False)[:17]
    assert len(prompt) >= 506 and len(tokens) == 17
    runner = ProbeRunner(config)
    report = dict(complete=False, cases=[], context=config.max_model_len, candidates=config.speculative_tokens,
                  verify_rows=16, timing_repeats=6,
                  model_index_sha256=hashlib.sha256(
                      (config.model_root / "model.safetensors.index.json").read_bytes()).hexdigest(),
                  physical_cards=os.environ["ASCEND_RT_VISIBLE_DEVICES"])

    def run_tokens(items, *, phase="decode", snapshot=0):
        sequences, requests, starts = map(list, zip(*items, strict=True))
        slots = [BatchSlot(req, tuple(ids), pos, phase, phase == "prefill")
                 for req, ids, pos in zip(requests, sequences, starts, strict=True)]
        for slot in slots:
            runner._reserve(slot, slot.position + len(slot.token_ids))
        runner._execute("target", slots, sequences, starts, snapshot_mode=snapshot)

    def commit(request, end):
        runner.cache.commit(runner.requests[request.request_id]["pages"], end)

    def prefill(position):
        req = RequestState(prompt[:position], 16, frozenset(), sampling=SamplingParams(temperature=1))
        assert runner.admit(req) == 0
        for start in range(0, position, config.long_prefill_token_threshold):
            end = min(position, start + config.long_prefill_token_threshold)
            run_tokens([(prompt[start:end], req, start)], phase="prefill")
            commit(req, end)
        return req

    def sequential(requests, positions, counts, accepted):
        logits, state, next_rows = [[] for _ in requests], {}, {}
        for step in range(max(counts) + 1):
            live = [i for i, count in enumerate(counts) if step <= count]
            run_tokens([([tokens[step]], requests[i], positions[i] + step) for i in live])
            for row, i in enumerate(live):
                req, pos = requests[i], positions[i]
                end = pos + step + 1
                commit(req, end)
                value = runner.logits(req, 0, row)
                if step < counts[i]:
                    logits[i].append(value)
                if step == accepted[i]:
                    next_rows[i] = value
                if step + 1 == accepted[i]:
                    state[i] = runner.hashes(req, range(pos, end))
        return logits, state, next_rows

    def wide(requests, positions, counts, accepted, measure_only=False):
        snapshot = 3 if max(counts) > 8 else 2
        started = perf_counter_ns()
        run_tokens([(tokens[:count], req, pos)
                    for req, pos, count in zip(requests, positions, counts, strict=True)], snapshot=snapshot)
        verify_ns = perf_counter_ns() - started
        assert runner._last_layout["logit_stride"] == (16 if snapshot == 3 else 8)
        if not measure_only:
            logits = [[runner.logits(req, row, index) for row in range(count)]
                      for index, (req, count) in enumerate(zip(requests, counts, strict=True))]
        runner.control_ids.fill_(-1)
        runner.control_values.fill_(-1)
        for index, (req, take, count) in enumerate(zip(requests, accepted, counts, strict=True)):
            if take < count:
                runner.control_ids[:, index] = runner.requests[req.request_id]["slot"]
                runner.control_values[:, index] = take
        restore_ns = 0
        if any(take < count for take, count in zip(accepted, counts, strict=True)):
            started = perf_counter_ns()
            runner._worker_call("run", runner.orthrus_restore_wide, runner.control_ids, runner.control_values,
                                *runner.resident[4:], *runner.resident[:2], len(requests),
                                config=runner.runconfig)
            restore_ns = perf_counter_ns() - started
        if measure_only:
            return dict(verify_ns=verify_ns, restore_ns=restore_ns)
        ends = [pos + take for pos, take in zip(positions, accepted, strict=True)]
        state = {}
        for index, (req, pos, end) in enumerate(zip(requests, positions, ends, strict=True)):
            commit(req, end)
            state[index] = runner.hashes(req, range(pos, end))
        run_tokens([([tokens[take]], req, end) for req, take, end in zip(requests, accepted, ends, strict=True)])
        return logits, state, {i: runner.logits(req, 0, i) for i, req in enumerate(requests)}

    def replay(fn, positions, counts, accepted, **options):
        requests = []
        try:
            requests.extend(prefill(pos) for pos in positions)
            return fn(requests, positions, counts, accepted, **options)
        finally:
            for req in requests:
                runner.release(req)

    runner.start()
    try:
        for positions, counts, accepted in (
                ((127,), (8,), (7,)), ((125, 254), (8, 5), (3, 4)),
                ((31,), (9,), (1,)), ((126,), (16,), (15,)), ((127,), (13,), (8,)),
                ((495,), (16,), (16,)),
                ((31, 126), (16, 16), (1, 14)), ((126, 255), (4, 16), (4, 11)),
                ((257, 498), (16, 12), (10, 3))):
            baseline, candidate = [replay(fn, positions, counts, accepted) for fn in (sequential, wide)]
            logits = [[compare(a, b) for a, b in zip(x, y, strict=True)]
                      for x, y in zip(baseline[0], candidate[0], strict=True)]
            restored = [{key: baseline[1][i][key] == candidate[1][i][key] for key in baseline[1][i]}
                        for i in range(len(positions))]
            next_rows = [compare(baseline[2][i], candidate[2][i]) for i in range(len(positions))]
            timings = [replay(wide, positions, counts, accepted, measure_only=True) for _ in range(report["timing_repeats"])]
            report["cases"].append(dict(positions=positions, counts=counts, accepted=accepted,
                                        logits=logits, restored=restored, next_row=next_rows, timings=timings))
            assert all(row["exact"] for request in logits for row in request), (positions, "logits")
            assert all(all(states.values()) for states in restored), (positions, "state")
            assert all(row["exact"] for row in next_rows), (positions, "continuation")
            print(positions, counts, accepted, timings, flush=True)
    finally:
        runner.close()
    report["complete"] = True
    Path("timing-results.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Compared", len(report["cases"]), "eight- and sixteen-row layouts", flush=True)
    for case in report["cases"]:
        assert all(row["exact"] for rows in case["logits"] for row in rows), case["positions"]
        assert all(all(state.values()) for state in case["restored"]), case["positions"]
        assert all(row["exact"] for row in case["next_row"]), case["positions"]


if __name__ == "__main__":
    main()
