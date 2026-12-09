"""Run DDTree32 with one actual target forward per tree."""

from time import monotonic_ns

import numpy as np
import torch
from serving.kv_cache import KVCache
from serving.orthrus.runner import candidate_count
from serving.orthrus.verification import served_prefix
from serving.weight import TP_BANK_SPECS

from ubtree_attention import commit_tree_host
from ubtree_parallel import ParallelTreeRunner
from ubtree_search import ddtree_prefixes, oracle_committed, rank_alternatives, single_split
from ubtree_verify_kernel import tree_model_host
from ubtree_vocab import (
    CANDIDATES, ROWS, SEGMENTS, VOCAB, merge_segment_candidates, segment_candidates_host,
)

NODES = 32
TREE_DEPTH = 16
TARGET_BANKS = 20
GATE_GAPS = (0.125, 0.25, 0.5, 1.0, 2.0)


def tree_layout(prefixes, anchor):
    indices = {prefix: i for i, prefix in enumerate(prefixes)}
    parents = [0]
    ids = [anchor]
    paths = [[0]]
    edges = {}
    for node, prefix in enumerate(prefixes[1:], 1):
        parent = indices[prefix[:-1]]
        if parent >= node:
            raise ValueError("The target verifier requires parents before children")
        token = prefix[-1]
        parents.append(parent)
        ids.append(token)
        paths.append([*paths[parent], node])
        edges[parent, token] = node
    return parents, ids, paths, edges


def walk_tree(decisions, edges):
    """Return produced tokens and the state slot corresponding to each committed input."""
    outputs, states = [], []
    node = 0
    while True:
        token = decisions[node]
        outputs.append(token)
        states.append(node)
        child = edges.get((node, token))
        if child is None:
            return outputs, states
        node = child


def tail_layout(position, parents, paths, block, allocate):
    """Choose one compatible leaf page chain for each node's causal read."""
    first = position // block
    inner = set(parents[1:])
    tables = [None] * len(paths)
    materialized = {}
    jobs = []
    for leaf, path in enumerate(paths):
        if leaf in inner:
            continue
        leaf_pages = []
        for logical in range(first, (position + len(path) - 1) // block + 1):
            end = min(position + len(path), (logical + 1) * block)
            last_node = path[end - position - 1]
            key = logical, last_node
            if key not in materialized:
                page = allocate()
                materialized[key] = page
                jobs.append((page, last_node, logical, end))
            leaf_pages.append(materialized[key])
        for depth, node in enumerate(path):
            if tables[node] is None:
                pages = (position + depth) // block - first + 1
                tables[node] = leaf_pages[:pages]
    return tables, jobs


class SharedTreeRunner(ParallelTreeRunner):
    """Store node states in the target's existing 32 resident slots."""

    def __init__(self, config, on_cache_event=None, *, compare_16=False, adaptive=False, exact=False, gate_gap=0.5):
        super().__init__(config, on_cache_event=on_cache_event)
        self.use_shared_tree = False
        self.compare_16 = compare_16
        self.adaptive = adaptive
        self.exact = exact
        self.gate_gap = gate_gap
        self.gate_active = False
        self.gate_exact = False
        self.gate_reference = None
        self.tree_budget = NODES
        self.direct_tree_attention = True
        # A node can straddle the anchor's page boundary, so leave two
        # private tail pages per node alongside the committed request's pages.
        self.pool_blocks += 2 * NODES
        self.cache = KVCache(self.cache.namespace, self.pool_blocks, config.max_model_len,
                             self.cache.block_size, on_event=on_cache_event)

        def shared(shape, dtype):
            return torch.empty((2, *shape), dtype=dtype).share_memory_()

        self.tree_inputs = [
            *(shared((NODES,), torch.int32) for _ in range(6)),
            shared((NODES, TREE_DEPTH), torch.int32),
            shared((NODES, 64), torch.bfloat16),
            shared((NODES, 64), torch.bfloat16),
            shared((2 * NODES, 8), torch.int32),
            shared((NODES, self.table_blocks), torch.int32),
        ]
        self.tree_accepted = shared((NODES,), torch.int32)
        self.tree_decisions = shared((NODES, 16), torch.float32)
        self.vocab_candidates = shared((ROWS, SEGMENTS, CANDIDATES), torch.int32)
        self.vocab_moments = shared((ROWS, SEGMENTS, 16), torch.float32)
        for field, tensor in enumerate([*self.tree_inputs, self.tree_accepted,
                                        self.tree_decisions,
                                        self.vocab_candidates, self.vocab_moments]):
            self._host_slabs[f"ddtree_{field}"] = tensor

    def compile_programs(self):
        programs = super().compile_programs()

        def meta(shape, dtype):
            return torch.empty((2, *shape), dtype=dtype, device="meta")

        ids, *layout = self.tree_inputs
        banks = [meta(shape, getattr(torch, dtype)) for _, shape, dtype in TP_BANK_SPECS[:TARGET_BANKS]]
        resident = [meta(shape, dtype) for shape, dtype in self.state_specs[:4]]
        self.tree_programs = {}
        budgets = ((16, NODES) if self.compare_16 else (16,) if self.adaptive else (NODES,))
        for budget in budgets:
            self.tree_programs[budget] = tree_model_host.compile(
                torch.empty_like(ids, device="meta"), *banks,
                *(torch.empty_like(arg, device="meta") for arg in layout), *resident,
                torch.empty_like(self.tree_decisions, device="meta"),
                budget, 0, 0, 0, 0, physical_rows=budget, tp_width=int(budget == 16),
                config=self.runconfig,
            )
        index = meta((NODES,), torch.int32)
        self.tree_commit = commit_tree_host.compile(
            index, torch.empty_like(layout[-1], device="meta"), *resident,
            0, 1, 1, 1, config=self.runconfig)
        vocab_logits = meta((ROWS, VOCAB), torch.bfloat16)
        vocab_args = (torch.empty_like(self.vocab_candidates, device="meta"),
                      torch.empty_like(self.vocab_moments, device="meta"))
        if not self.adaptive or self.compare_16:
            self.vocab_shortlist = segment_candidates_host.compile(
                vocab_logits, ROWS, *vocab_args, normalize=True, config=self.runconfig)
            programs.append(self.vocab_shortlist)
        if self.exact:
            self.vocab_early = segment_candidates_host.compile(
                vocab_logits, 4, *vocab_args, normalize=False, config=self.runconfig)
            programs.append(self.vocab_early)
        return [*programs, *self.tree_programs.values(), self.tree_commit]

    def _pack_tree(self, position, parents, ids, paths, original, allocate, scratch):
        count = len(ids)
        input_ids, valid, rows, positions, slots, parent_ids, ancestors, cos, sin, jobs, tables = self.tree_inputs
        positions.zero_()
        rows.fill_(count)
        for tensor in (input_ids, valid, slots, parent_ids, ancestors, tables, sin):
            tensor.zero_()
        cos.fill_(1)
        input_ids.numpy()[:, :count] = ids
        valid[:, :count] = 1
        node_ids = np.arange(count, dtype=np.int32)
        rows.numpy()[:, :count] = node_ids
        slots.numpy()[:, :count] = node_ids
        parent_ids.numpy()[:, :count] = parents
        rope_pos = [position + len(path) - 1 for path in paths]
        positions.numpy()[:, :count] = rope_pos
        cos[:, :count] = self.cos[rope_pos]
        sin[:, :count] = self.sin[rope_pos]

        block = self.cache.block_size
        first = position // block
        ancestor_array = ancestors.numpy()
        table_array = tables.numpy()
        table_array[:, :count, :first] = original.pages[:first]
        for node, path in enumerate(paths):
            ancestor_array[:, node, :len(path)] = path
        if scratch:
            return 1

        tail_tables, tail_jobs = tail_layout(position, parents, paths, block, allocate)
        for node, tail in enumerate(tail_tables):
            table_array[:, node, first:first + len(tail)] = tail
        jobs.numpy()[:, :len(tail_jobs), :4] = tail_jobs
        return len(tail_jobs)

    def _verify_tree(self, slot, parents, ids, paths, edges):
        record = self.requests[slot.request.request_id]
        position = slot.position
        if record["slot"] != 0 or record["pages"].length != position:
            raise RuntimeError("Shared tree requires one synchronized committed prefix in slot zero")
        original = record["pages"]
        first, partial = divmod(position, self.cache.block_size)
        source = original.pages[first] if partial else 0
        allocated = set()

        def allocate():
            page = self.cache._allocate()
            allocated.add(page)
            return page

        try:
            started = monotonic_ns()
            # The native attention reader loads its staged tile for a partial
            # last page. A full or crossed page uses the compatible page path.
            direct = (self.direct_tree_attention
                      and partial + max(map(len, paths)) < self.cache.block_size)
            scratch = allocate() if direct else 0
            tail_count = self._pack_tree(position, parents, ids, paths, original, allocate, scratch)
            if direct:
                self.tree_stats["direct_tree_calls"] += 1
            self.tree_stats["tree_tail_pages"] += tail_count
            self.tree_stats["tree_setup_ns"] += monotonic_ns() - started

            started = monotonic_ns()
            inputs, *layout = self.tree_inputs
            self._worker_call("run", self.tree_programs[self.tree_budget], inputs, *self.banks[:TARGET_BANKS],
                              *layout, *self.resident[:4],
                              self.tree_decisions, len(ids), position, source, tail_count, scratch,
                              config=self.runconfig)
            elapsed = monotonic_ns() - started
            self.tree_stats["tree_device_call_ns"] += elapsed
            if direct:
                self.tree_stats["staged_tree_verify_ns"] += elapsed
            self.tree_stats[f"target_calls_rows_{len(ids)}"] += 1
            self.tree_stats[f"target_ns_rows_{len(ids)}"] += elapsed
            self.spec_stats["verify_calls"] += 1
            self.tree_stats["tree_calls"] += 1
            self.tree_stats["tree_nodes"] += len(ids)
            decisions = self._merge_packed_decisions(
                self.tree_decisions[:, :self.tree_budget], list(range(len(ids))), self.tree_budget,
            )
            emitted, states = walk_tree(decisions, edges)
            served, _ = served_prefix(slot.request, slot.generated_count, emitted)
            if not served:
                raise RuntimeError("A tree step must commit at least the anchor")
            winner = states[len(served) - 1]
            self.spec_stats["verify_ns"] += monotonic_ns() - started

            started = monotonic_ns()
            end = position + len(served)
            if direct:
                self._reserve(slot, end)
                self.tree_accepted.numpy()[:, :len(served)] = states[:len(served)]
                self._worker_call("run", self.tree_commit, self.tree_accepted, self.tables,
                                  *self.resident[:4], position, scratch, len(served), winner,
                                  config=self.runconfig)
                self.cache.commit(original, end)
            else:
                if winner:
                    self._clone_state(winner, 0)
                last = (end + self.cache.block_size - 1) // self.cache.block_size
                tail = self.tree_inputs[-1][0, winner, first:last].tolist()
                for page in original.pages[first:]:
                    self.cache._drop(page)
                original.pages[first:] = tail
                allocated.difference_update(tail)
                self.cache.commit(original, end)
                original.dirty_from = None
                self.tables[:, 0].copy_(self.cache.table(original))
            record["draft_page_count"] = len(original.pages)
            self.spec_stats["restore_ns"] += monotonic_ns() - started
            self.spec_stats["accepted"] += max(0, len(served) - 1)
            return [served]
        finally:
            for page in allocated:
                self.cache._drop(page)

    def _tree_shortlist(self, count):
        logits = self.draft_output[1][1][0]
        started = monotonic_ns()
        self._worker_call("run", self.vocab_shortlist, logits, count, self.vocab_candidates,
                          self.vocab_moments, config=self.runconfig)
        self.tree_stats["tree_vocab_device_ns"] += monotonic_ns() - started
        started = monotonic_ns()
        tokens, scores = merge_segment_candidates(self.vocab_candidates.numpy(), self.vocab_moments.numpy(), count)
        self.tree_stats["tree_vocab_merge_ns"] += monotonic_ns() - started
        return tokens, scores

    def _exact_alternatives(self, guesses):
        logits = self.draft_output[1][1][0]
        self._worker_call("run", self.vocab_early, logits, 4, self.vocab_candidates,
                          self.vocab_moments, config=self.runconfig)
        ids, scores = merge_segment_candidates(self.vocab_candidates.numpy(), None, 4, limit=2)
        return [(pos, pair[1], values[0] - values[1])
                for pos, (pair, values) in enumerate(zip(ids, scores, strict=True)) if pair[0] == guesses[pos]]

    def _trial_batch(self, slots, publish_outputs=None, *, prepared=None):
        gated = self.gate_active or self.gate_reference is not None
        if not (self.use_shared_tree or gated) or len(slots) != 1 or slots[0].phase != "decode":
            return super()._trial_batch(slots, publish_outputs, prepared=prepared)
        slot, = slots
        count = candidate_count(self.settings, slot)
        if count == 0 or slot.request.sampling.temperature:
            return super()._trial_batch(slots, publish_outputs, prepared=prepared)

        if gated:
            # Prefer the native scratch-page path. Boundary rounds retain the
            # original verifier and avoid tree tail materialization.
            if count < 8 or slot.position % self.cache.block_size + min(count, 12) + 1 >= self.cache.block_size:
                return super()._trial_batch(slots, publish_outputs, prepared=prepared)
            proposals = self._propose([(slot, count)]) if prepared is None else prepared
            (guesses, _), = proposals
            decisions = self._draft_inputs(1)[7].numpy()
            self.tree_stats["gate_checks"] += 1
            if self.gate_reference is not None:
                remaining = self.gate_reference[slot.generated_count:slot.generated_count + count + 1]
                linear = oracle_committed([tuple(guesses[:i]) for i in range(count + 1)], remaining)
                candidates = {"": rank_alternatives(guesses, decisions, VOCAB)}
                if self.exact:
                    candidates["exact_"] = self._exact_alternatives(guesses)
                for kind, options in candidates.items():
                    for gap in GATE_GAPS:
                        prefixes = single_split(guesses, options, gap)
                        if prefixes is not None:
                            extra = oracle_committed(prefixes, remaining) - linear
                            self.tree_stats[f"gate_replay_{kind}checks_{gap}"] += 1
                            self.tree_stats[f"gate_replay_{kind}extra_{gap}"] += extra
                            self.tree_stats[f"gate_replay_{kind}wins_{gap}"] += extra > 0
                            self.tree_stats[f"gate_replay_{kind}losses_{gap}"] += extra < 0
            else:
                started = monotonic_ns()
                options = (self._exact_alternatives(guesses) if self.gate_exact else
                           rank_alternatives(guesses, decisions, VOCAB))
                prefixes = single_split(guesses, options, self.gate_gap)
                layout = tree_layout(prefixes, slot.token_ids[0]) if prefixes is not None else None
                self.tree_stats["gate_ns"] += monotonic_ns() - started
                if layout is not None:
                    self.tree_stats["gate_selected"] += 1
                    return self._verify_tree(slot, *layout)
            return super()._trial_batch(slots, publish_outputs, prepared=proposals)

        self._propose([(slot, count)])
        started = monotonic_ns()
        tokens, scores = self._tree_shortlist(count)
        prefixes = ddtree_prefixes(tokens, scores, self.tree_budget)
        layout = tree_layout(prefixes, slot.token_ids[0])
        self.tree_stats["selection_ns"] += monotonic_ns() - started
        self.spec_stats["proposed"] += len(prefixes) - 1 - count
        return self._verify_tree(slot, *layout)
