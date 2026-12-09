"""Test deferred branch reuse against normal K16 with real greedy verification."""

import asyncio
from collections import Counter
from time import monotonic_ns

from benchmark import atomic_json, benchmark_client, stream_request
from ubtree_probe import CODE_DATASETS, MAX_LOGIT_GAP, first_rejection, prefix_hits, saved_cases, token_rank


POLICIES = {"linear": 0, "early": 2, "through_six": 6}
MIN_TAIL = 3
MAX_TAIL = 7


class BranchReuse:
    def __init__(self, runner):
        self.runner = runner
        self.propose_impl = runner._propose
        self.batch_impl = runner._run_batch
        self.counters = Counter()
        self.configure(0)
        runner._propose = self.propose
        runner._run_batch = self.run_batch

    def configure(self, max_depth):
        self.max_depth = max_depth
        self.pending = self.current = None
        self.counters.clear()

    def propose(self, requests, *, feedback_index=None, logit_buffer=0):
        if not self.max_depth:
            return self.propose_impl(requests, feedback_index=feedback_index, logit_buffer=logit_buffer)
        if len(requests) != 1 or feedback_index is not None:
            raise RuntimeError("Branch reuse requires one fixed-head greedy request")
        slot, count = requests[0]
        key = slot.request.request_id, slot.position, slot.token_ids[0]
        pending, self.pending = self.pending, None
        if pending is not None and pending[0] == key and count >= MIN_TAIL:
            reused = pending[1][:count]
            self.current = reused, None
            self.counters["reused_rounds"] += 1
            self.runner.spec_stats["rounds"] += 1
            self.runner.spec_stats["proposed"] += len(reused)
            return [(reused, None)]

        proposals = self.propose_impl(requests, feedback_index=feedback_index, logit_buffer=logit_buffer)
        (guesses, law), = proposals
        if law is not None:
            raise RuntimeError("Branch reuse does not support sampled proposals")
        self.current = guesses, self.runner.draft_output[1][1][logit_buffer]
        return proposals

    def run_batch(self, slots, *args, **kwargs):
        self.current = None
        emitted = self.batch_impl(slots, *args, **kwargs)
        if self.current is None:
            return emitted

        guesses, logits = self.current
        if logits is None:
            self.counters["reused_accepted"] += prefix_hits(guesses, emitted[0])
            self.counters["reused_output_tokens"] += len(emitted[0])
            return emitted

        slot = slots[0]
        miss = first_rejection(guesses, emitted[0])
        if miss is None or miss >= self.max_depth or len(guesses) - miss - 1 < MIN_TAIL:
            return emitted
        correction = emitted[0][miss]
        if (correction in slot.request.stop_token_ids or
                slot.request.max_tokens - slot.generated_count - len(emitted[0]) <= MIN_TAIL):
            return emitted

        started = monotonic_ns()
        scores = self.runner._read_sampling_logits(logits, miss, 1)[0].float()
        gap = float(scores[guesses[miss]] - scores[correction])
        match = gap <= MAX_LOGIT_GAP and token_rank(scores, guesses[miss], correction) == 2
        self.counters["gate_checks"] += 1
        self.counters["gate_ns"] += monotonic_ns() - started
        if match:
            key = slot.request.request_id, slot.position + len(emitted[0]), correction
            self.pending = key, guesses[miss + 1:miss + 1 + MAX_TAIL]
            self.counters[f"armed_position_{miss + 1}"] += 1
        return emitted


async def measure(engine, config, args, report, workload, result, output):
    from serving.api import app

    app.state.engine = engine
    reuse = BranchReuse(engine.runner)
    async with benchmark_client(app, 1, True) as client:
        for domain, cases in saved_cases(args, report, workload, CODE_DATASETS):
            totals = {policy: Counter() for policy in POLICIES}
            records = dict(requests=0, matched_requests=0, matched_output_tokens=0,
                           mismatches=dict.fromkeys(POLICIES, 0), policies={})
            result["datasets"][domain] = records
            warmup = cases[0][0]
            for depth in POLICIES.values():
                reuse.configure(depth)
                await stream_request(client, warmup, {
                    "model": config.served_model_name, "prompt": warmup["tokens"],
                    "temperature": 0, "max_tokens": min(32, args.max_tokens),
                })
            for index, (case, truth) in enumerate(cases):
                observations = {}
                order = tuple(POLICIES)
                start = index % len(order)
                for policy in order[start:] + order[:start]:
                    reuse.configure(POLICIES[policy])
                    counters = engine.runner.spec_stats
                    before = {key: counters.get(key, 0) for key in ("rounds", "draft_ns", "verify_ns", "verify_calls")}
                    started = monotonic_ns()
                    measured = await stream_request(client, case, {
                        "model": config.served_model_name, "prompt": case["tokens"],
                        "temperature": 0, "max_tokens": args.max_tokens,
                    })
                    elapsed = monotonic_ns() - started
                    if measured["tokens"] != truth:
                        records["mismatches"][policy] += 1
                        observations[policy] = None
                    else:
                        observations[policy] = dict(reuse.counters, wall_ns=elapsed, **{
                            key: counters.get(key, 0) - value for key, value in before.items()
                        })
                records["requests"] += 1
                if all(value is not None for value in observations.values()):
                    records["matched_requests"] += 1
                    records["matched_output_tokens"] += len(truth)
                    for policy, value in observations.items():
                        totals[policy].update(value)
                records["policies"] = {policy: dict(counter) for policy, counter in totals.items()}
                for counts in records["policies"].values():
                    if counts.get("wall_ns"):
                        counts["e2e_tok_s"] = records["matched_output_tokens"] * 1e9 / counts["wall_ns"]
                        counts["fresh_draft_rounds"] = counts["rounds"] - counts.get("reused_rounds", 0)
                atomic_json(output, result)
                print(f"Live branch reuse {domain}: {records['requests']}/{len(cases)} requests", flush=True)


def run_live(config, args, report, workload):
    from serving.engine import InferenceEngine

    output = args.output / "ubtree_live.json"
    result = dict(complete=False, comparison="live deferred branch reuse", context=args.context,
                  max_tokens=args.max_tokens, max_logit_gap=MAX_LOGIT_GAP, max_tail=MAX_TAIL,
                  min_tail=MIN_TAIL, depths=POLICIES, source_pins=report["source_pins"],
                  head_hashes=report["head_hashes"], baseline=report["reused_baseline"], datasets={})
    atomic_json(output, result)
    engine = InferenceEngine(config)
    try:
        print("Starting K16 live branch reuse on TP2 (model load and PyPTO compilation)", flush=True)
        engine.start()
        asyncio.run(measure(engine, config, args, report, workload, result, output))
    finally:
        engine.stop()
    result["complete"] = True
    atomic_json(output, result)
    print(f"UBTree live results: {output}", flush=True)
