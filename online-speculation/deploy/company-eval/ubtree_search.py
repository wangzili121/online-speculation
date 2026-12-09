"""Budgeted search over candidate edges from an Orthrus draft."""

import heapq
import math


def _log_softmax(values):
    peak = max(values)
    normalizer = peak + math.log(sum(math.exp(value - peak) for value in values))
    return [value - normalizer for value in values]


def best_paths(tokens, logits, *, edge_scores=None, beam_width=4):
    """Rank complete paths by candidate log-probability with optional adjacent-pair scores."""
    beam = [(0.0, ())]
    for depth, (ids, unary) in enumerate(zip(tokens, logits, strict=True)):
        expanded = []
        for score, path in beam:
            values = unary
            if edge_scores is not None:
                predecessor = tokens[depth - 1].index(path[-1]) if depth else 0
                values = [u + v for u, v in zip(unary, edge_scores[depth][predecessor], strict=True)]
            for token, logp in zip(ids, _log_softmax(values), strict=True):
                expanded.append((score + logp, path + (token,)))
        beam = sorted(expanded, key=lambda item: (-item[0], item[1]))[:beam_width]
    return beam


def prefix_mass(path, tokens, logits, edge_scores):
    logp = 0.0
    predecessor = 0
    masses = []
    for depth, token in enumerate(path):
        if token not in tokens[depth]:
            return masses
        values = logits[depth]
        if edge_scores is not None:
            values = [u + v for u, v in zip(values, edge_scores[depth][predecessor], strict=True)]
        predecessor = tokens[depth].index(token)
        logp += _log_softmax(values)[predecessor]
        masses.append(math.exp(logp))
    return masses


def ddtree_prefixes(tokens, log_probs, budget):
    """Select prefixes in decreasing joint probability, counting the anchor once."""
    if budget < 1:
        raise ValueError("The tree budget must include its anchor")
    rows = [sorted(zip(ids, weights, strict=True), key=lambda pair: (-pair[1], pair[0]))
            for ids, weights in zip(tokens, log_probs, strict=True)]
    chosen = [()]
    if budget == 1 or not rows or not rows[0]:
        return chosen

    def entry(prefix_cost, prefix, rank):
        token, logp = rows[len(prefix)][rank]
        return prefix_cost - logp, (*prefix, token), prefix_cost, rank

    heap = [entry(0.0, (), 0)]
    while heap and len(chosen) < budget:
        cost, path, parent_cost, rank = heapq.heappop(heap)
        chosen.append(path)
        depth = len(path)
        if rank + 1 < len(rows[depth - 1]):
            heapq.heappush(heap, entry(parent_cost, path[:-1], rank + 1))
        if depth < len(rows) and rows[depth]:
            heapq.heappush(heap, entry(cost, path, 0))
    return chosen


def oracle_committed(prefixes, reference):
    """Count the matched prefix and the target's next token if one remains."""
    tree = set(prefixes)
    path = ()
    for token in reference:
        path = (*path, token)
        if path not in tree:
            return len(path)
    return len(path)


def packed_paths(tokens, logits, row_budget, *, edge_scores=None, baseline=None,
                 minimum_suffix=2, max_gap=1.5, min_expected_gain=0.25):
    """Select two projected paths sharing the anchor, charging repeated rows to the budget."""
    depth = min(len(tokens), row_budget // 2 - 1, 7)
    if depth < minimum_suffix:
        return None
    edges = edge_scores[:depth] if edge_scores is not None else None
    paths = best_paths(tokens[:depth], logits[:depth], edge_scores=edges, beam_width=8)
    score, first = paths[0]
    # A new leaf can add acceptance at its branch point, but shortening a
    # confident ordinary K16 path can lose more tokens than the fork adds.
    first_mass = sum(prefix_mass(first, tokens, logits, edge_scores))
    minimum_mass = 0.0 if baseline is None else sum(prefix_mass(baseline, tokens, logits, edge_scores)) + min_expected_gain
    best = None
    for alternate_score, alternate in paths[1:]:
        split = next(i for i, pair in enumerate(zip(first, alternate, strict=True)) if pair[0] != pair[1])
        if depth - split >= minimum_suffix and score - alternate_score <= max_gap:
            mass = first_mass + sum(prefix_mass(alternate, tokens, logits, edge_scores)[split:])
            if mass >= minimum_mass and (best is None or mass > best[0]):
                best = (mass, alternate)
    return None if best is None else (first, best[1])


def select_verified(chunks, decisions):
    """Return the longest greedy continuation and the packed lane owning its state."""
    winner = None
    for lane, (chunk, picked) in enumerate(zip(chunks, decisions, strict=True)):
        if len(chunk) != len(picked) or not chunk:
            raise ValueError("Verification needs exactly one target decision per input token")
        correct = next((i + 1 for i, (guess, actual) in enumerate(zip(chunk[1:], picked)) if guess != actual),
                       len(chunk))
        emitted = picked[:correct]
        if winner is not None:
            existing = winner[1]
            common = min(len(emitted), len(existing))
            if emitted[:common] != existing[:common]:
                raise RuntimeError("Target logits selected different tokens on a shared branch prefix")
        if winner is None or len(emitted) > len(winner[1]):
            winner = (lane, emitted)
    return winner
