"""Replay a score-selected small tree using a saved greedy trajectory.

Each proposed tree respects the existing candidate-node cap. The saved AR
continuation selects a path as an oracle for a future tree verifier. The
actual PyPTO verifier runs on that one path to advance its live state.
"""

import asyncio
from collections import Counter

from benchmark import atomic_json, benchmark_client, stream_request
from ubtree_probe import first_rejection, saved_cases


DATASETS = ("mbpp", "humaneval")
POLICIES = {"linear": (), "early": (0, 1), "middle": (2, 3, 4, 5)}
SIDE_NODES = 3
MAX_GAP = 0.5


def prefix_hits(proposed, truth):
    miss = first_rejection(proposed, truth)
    return min(len(proposed), len(truth)) if miss is None else miss


def budgeted_paths(guesses, depths, candidate):
    """Pick one fork using only draft logits. Both paths share its prefix."""
    trunk = len(guesses) - SIDE_NODES
    eligible = [(gap, depth, token) for depth in depths if depth < trunk
                for token, gap in (candidate(depth),)]
    if not eligible:
        return guesses, None, None
    gap, depth, token = min(eligible)
    if gap > MAX_GAP:
        return guesses, None, None
    primary = guesses[:trunk]
    alternate = [*guesses[:depth], token, *guesses[depth + 1:depth + SIDE_NODES]]
    assert len(primary) + len(alternate) - depth == len(guesses)
    return primary, alternate, depth


class TreeReplay:
    def __init__(self, runner):
        self.runner = runner
        self.propose_impl = runner._propose
        self.depths = ()
        self.truth = []
        self.counters = Counter()
        runner._propose = self.propose

    def propose(self, requests, *, feedback_index=None, logit_buffer=0):
        proposals = self.propose_impl(requests, feedback_index=feedback_index, logit_buffer=logit_buffer)
        if not self.depths:
            return proposals
        if len(proposals) != 1 or proposals[0][1] is not None:
            raise RuntimeError("Small-tree replay expects one greedy block per round")
        guesses = proposals[0][0]
        logits = self.runner.draft_output[1][1][logit_buffer]

        def second(depth):
            scores = self.runner._read_sampling_logits(logits, depth, 1)[0].float()
            best = guesses[depth]
            if int(scores.argmax()) != best:
                raise RuntimeError("Draft logits do not reproduce the packed greedy decision")
            score = float(scores[best])
            scores[best] = -float("inf")
            token = int(scores.argmax())
            return token, score - float(scores[token])

        primary, alternate, depth = budgeted_paths(guesses, self.depths, second)
        if alternate is None:
            return proposals
        self.counters["forks"] += 1
        self.counters[f"fork_position_{depth + 1}"] += 1
        slot = requests[0][0]
        offset = slot.generated_count
        # Use the AR output only after building the tree. At an off-reference
        # anchor, continue normally and discard the request from paired totals.
        if not 0 < offset <= len(self.truth) or slot.token_ids[0] != self.truth[offset - 1]:
            return proposals
        continuation = self.truth[offset:]
        if prefix_hits(alternate, continuation) > prefix_hits(primary, continuation):
            self.counters["alternate_paths_used"] += 1
            return [(alternate, None)]
        return [(primary, None)]


async def measure(engine, config, args, report, workload, result, output):
    from serving.api import app

    app.state.engine = engine
    replay = TreeReplay(engine.runner)
    async with benchmark_client(app, 1, True) as client:
        for domain, cases in saved_cases(args, report, workload, DATASETS):
            paired = {policy: Counter() for policy in POLICIES}
            records = dict(requests=0, matched_requests=0, matched_output_tokens=0,
                           mismatches=dict.fromkeys(POLICIES, 0), policies={})
            result["datasets"][domain] = records
            for case, truth in cases:
                observations = {}
                replay.truth = truth
                for policy, depths in POLICIES.items():
                    replay.depths = depths
                    replay.counters.clear()
                    before = engine.runner.spec_stats["rounds"]
                    measured = await stream_request(client, case, {
                        "model": config.served_model_name, "prompt": case["tokens"],
                        "temperature": 0, "max_tokens": args.max_tokens,
                    })
                    observations[policy] = dict(replay.counters, draft_rounds=engine.runner.spec_stats["rounds"] - before)
                    records["mismatches"][policy] += measured["tokens"] != truth
                    if measured["tokens"] != truth:
                        observations[policy] = None
                records["requests"] += 1
                if all(obs is not None for obs in observations.values()):
                    records["matched_requests"] += 1
                    records["matched_output_tokens"] += len(truth)
                    for policy, observation in observations.items():
                        paired[policy].update(observation)
                records["policies"] = {policy: dict(counter) for policy, counter in paired.items()}
                atomic_json(output, result)
                print(f"Replay {domain}: {records['requests']}/{len(cases)} requests, "
                      f"{records['matched_requests']} matched across all policies", flush=True)


def run_replay(config, args, report, workload):
    from serving.engine import InferenceEngine

    output = args.output / "ubtree_replay.json"
    result = dict(complete=False, comparison="fixed candidate budget, oracle path replay",
                  max_candidates=15, side_nodes=SIDE_NODES, max_logit_gap=MAX_GAP, context=args.context,
                  max_tokens=args.max_tokens, source_pins=report["source_pins"], head_hashes=report["head_hashes"],
                  baseline=report["reused_baseline"], datasets={})
    atomic_json(output, result)
    engine = InferenceEngine(config)
    try:
        print("Starting K16 small-tree replay on TP2 (model load and PyPTO compilation)", flush=True)
        engine.start()
        asyncio.run(measure(engine, config, args, report, workload, result, output))
    finally:
        engine.stop()
    result["complete"] = True
    atomic_json(output, result)
    print(f"UBTree replay: {output}", flush=True)
