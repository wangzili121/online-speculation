"""Measure where a fixed K16 draft misses its saved greedy reference."""

import asyncio
from collections import Counter
import random

from benchmark import atomic_json, benchmark_client, request_batches, stream_request


CODE_DATASETS = ("mbpp", "humaneval")
DATASETS = (*CODE_DATASETS, "livecodebench", "mt-bench")
MAX_LOGIT_GAP = 0.5


def first_rejection(guesses, emitted):
    return next((i for i, (guess, token) in enumerate(zip(guesses, emitted)) if guess != token), None)


def prefix_hits(proposed, truth):
    miss = first_rejection(proposed, truth)
    return min(len(proposed), len(truth)) if miss is None else miss


def token_rank(scores, winner, target):
    if scores.argmax().item() != winner:
        raise RuntimeError("Draft logits do not reproduce the packed greedy decision")
    value = scores[target]
    # The packed selector breaks ties by choosing the smaller global token ID.
    return 1 + int((scores > value).sum()) + int((scores[:target] == value).sum())


class Coverage:
    def __init__(self, runner):
        self.runner = runner
        self.propose_impl = runner._propose
        self.batch_impl = runner._run_batch
        self.counters = Counter()
        self.truth = None
        self.proposal = None
        runner._propose = self.propose
        runner._run_batch = self.run_batch

    def propose(self, requests, *, feedback_index=None, logit_buffer=0):
        proposals = self.propose_impl(requests, feedback_index=feedback_index, logit_buffer=logit_buffer)
        if len(proposals) != 1 or proposals[0][1] is not None or self.proposal is not None:
            raise RuntimeError("Probe expects one greedy draft block per round")
        self.proposal = (proposals[0][0], self.runner.draft_output[1][1][logit_buffer])
        return proposals

    def run_batch(self, slots, *args, **kwargs):
        self.proposal = None
        outputs = self.batch_impl(slots, *args, **kwargs)
        if self.proposal is None or self.truth is None:
            return outputs
        guesses, logits = self.proposal
        emitted = outputs[0]
        offset = slots[0].generated_count
        self.counters["draft_rounds"] += 1
        if list(emitted) != self.truth[offset:offset + len(emitted)]:
            return outputs
        miss = first_rejection(guesses, emitted)
        if miss is None:
            return outputs
        target = emitted[miss]
        scores = self.runner._read_sampling_logits(logits, miss, 1)[0].float()
        rank = token_rank(scores, guesses[miss], target)
        bucket = "2" if rank == 2 else "3-4" if rank <= 4 else "5-8" if rank <= 8 else "9+"
        self.counters["rejections"] += 1
        self.counters[f"position_{miss + 1}"] += 1
        self.counters[f"rank_{bucket}"] += 1
        if miss < 2:
            self.counters["first_two_rejections"] += 1
            self.counters[f"first_two_rank_{bucket}"] += 1
            if rank == 2:
                remaining = self.truth[offset + miss + 1:]
                tail = guesses[miss + 1:]
                tail_match = first_rejection(tail, remaining)
                if tail_match is None:
                    tail_match = min(len(tail), len(remaining))
                # The linear verifier already emitted the correction. Count
                # only possible additional output after that correction.
                self.counters["early_rank2_extra_token_upper_bound"] += min(len(remaining), tail_match + 1)
        return outputs


def saved_cases(args, report, workload, datasets):
    reference = {row["id"]: row["tokens"] for batch in report["phases"]["ar_stream"]["batches"]
                 for row in batch["requests"]}
    cohorts = {batch[0]["domain"]: batch for batch in request_batches(workload["stream"], True)}
    for domain in datasets:
        pool = cohorts[domain]
        count = min(args.ubtree_probe_count, len(pool))
        indices = sorted(random.Random(args.seed).sample(range(len(pool)), count))
        yield domain, [(pool[i], reference[pool[i]["id"]]) for i in indices]


async def measure(engine, args, report, workload, result, output):
    from serving.api import app

    app.state.engine = engine
    coverage = Coverage(engine.runner)
    async with benchmark_client(app, 1, True) as client:
        for domain, cases in saved_cases(args, report, workload, DATASETS):
            stats = Counter()
            for case, truth in cases:
                coverage.truth = truth
                coverage.counters.clear()
                measured = await stream_request(client, case, {
                    "model": engine.config.served_model_name, "prompt": case["tokens"],
                    "temperature": 0, "max_tokens": args.max_tokens,
                })
                coverage.truth = None
                stats["requests"] += 1
                if measured["tokens"] == truth:
                    stats["matched_requests"] += 1
                    stats["matched_output_tokens"] += len(truth)
                    stats.update(coverage.counters)
                else:
                    stats["ar_mismatches"] += 1
                result["datasets"][domain] = dict(stats)
                atomic_json(output, result)
                print(f"Probe {domain}: {stats['requests']}/{len(cases)}, "
                      f"{stats['rejections']} first rejections", flush=True)


def run_probe(config, args, report, workload):
    from serving.engine import InferenceEngine

    available = {row["domain"] for batch in workload["stream"] for row in batch}
    if not set(DATASETS) <= available:
        raise ValueError("Saved workload must cover all four probe datasets")
    output = args.output / "ubtree_summary.json"
    result = dict(complete=False, width=16, context=args.context, max_tokens=args.max_tokens,
                  source_pins=report["source_pins"], head_hashes=report["head_hashes"],
                  baseline=report["reused_baseline"], datasets={})
    atomic_json(output, result)
    engine = InferenceEngine(config)
    try:
        print("Starting K16 rejection probe on TP2 (model load and PyPTO compilation)", flush=True)
        engine.start()
        asyncio.run(measure(engine, args, report, workload, result, output))
    finally:
        engine.stop()
    result["complete"] = True
    atomic_json(output, result)
    print(f"UBTree coverage: {output}", flush=True)
