"""Run DDTree32 with one actual target forward per tree."""

from time import monotonic_ns

import torch
from serving.kv_cache import KVCache
from serving.orthrus.runner import candidate_count
from serving.orthrus.verification import served_prefix
from serving.weight import TP_BANK_SPECS

from ubtree_parallel import ParallelTreeRunner
from ubtree_search import ddtree_prefixes
from ubtree_verify_kernel import tree_model_host
from ubtree_vocab import (
    PANEL, PANELS, PANEL_CHOICES, ROWS, VOCAB, gather_panels_host, normalized_shortlist,
    panel_moments_host, select_panels,
)

NODES = 32
TREE_DEPTH = 16
TARGET_BANKS = 20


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


class SharedTreeRunner(ParallelTreeRunner):
    """Store node states in the target's existing 32 resident slots."""

    def __init__(self, config, on_cache_event=None):
        super().__init__(config, on_cache_event=on_cache_event)
        self.use_shared_tree = False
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
            shared((NODES, self.table_blocks), torch.int32),
        ]
        self.tree_decisions = shared((NODES, 16), torch.float32)
        self.vocab_stats = shared((PANELS, 2 * ROWS), torch.float32)
        self.vocab_panels = shared((ROWS, PANEL_CHOICES), torch.int32)
        self.vocab_candidates = shared((ROWS, PANEL_CHOICES * PANEL), torch.bfloat16)
        for field, tensor in enumerate([*self.tree_inputs, self.tree_decisions, self.vocab_stats,
                                        self.vocab_panels, self.vocab_candidates]):
            self._host_slabs[f"ddtree_{field}"] = tensor

    def compile_programs(self):
        programs = super().compile_programs()

        def meta(shape, dtype):
            return torch.empty((2, *shape), dtype=dtype, device="meta")

        ids, *layout = self.tree_inputs
        banks = [meta(shape, getattr(torch, dtype)) for _, shape, dtype in TP_BANK_SPECS[:TARGET_BANKS]]
        resident = [meta(shape, dtype) for shape, dtype in self.state_specs[:4]]
        self.shared_tree_program = tree_model_host.compile(
            torch.empty_like(ids, device="meta"), *banks,
            *(torch.empty_like(arg, device="meta") for arg in layout), *resident,
            meta((NODES, 124160), torch.bfloat16), torch.empty_like(self.tree_decisions, device="meta"),
            NODES, 0, 0, config=self.runconfig)
        vocab_logits = meta((ROWS, VOCAB), torch.bfloat16)
        self.vocab_reduce = panel_moments_host.compile(
            vocab_logits, torch.empty_like(self.vocab_stats, device="meta"), config=self.runconfig)
        self.vocab_gather = gather_panels_host.compile(
            vocab_logits, torch.empty_like(self.vocab_panels, device="meta"), ROWS,
            torch.empty_like(self.vocab_candidates, device="meta"), config=self.runconfig)
        return [*programs, self.shared_tree_program, self.vocab_reduce, self.vocab_gather]

    def start(self):
        super().start()
        try:
            self.tree_logits = self._allocate((NODES, 124160), torch.bfloat16)
        except BaseException:
            self.close()
            raise

    def _pack_tree(self, position, parents, ids, paths, original, allocated):
        count = len(ids)
        input_ids, valid, rows, positions, slots, parent_ids, ancestors, cos, sin, tables = self.tree_inputs
        positions.fill_(0)
        rows.fill_(count)
        for tensor in (input_ids, valid, slots, parent_ids, ancestors, tables, sin):
            tensor.zero_()
        cos.fill_(1)
        input_ids[:, :count] = torch.tensor(ids, dtype=torch.int32)
        valid[:, :count] = 1
        node_ids = torch.arange(count, dtype=torch.int32)
        rows[:, :count] = node_ids
        slots[:, :count] = node_ids
        parent_ids[:, :count] = torch.tensor(parents, dtype=torch.int32)
        rope_pos = [position + len(path) - 1 for path in paths]
        positions[:, :count] = torch.tensor(rope_pos, dtype=torch.int32)
        cos[:, :count] = self.cos[rope_pos]
        sin[:, :count] = self.sin[rope_pos]

        block = self.cache.block_size
        first = position // block
        history = original.pages[:first]
        for node, (path, end) in enumerate(zip(paths, rope_pos, strict=True)):
            ancestors[:, node, :len(path)] = torch.tensor(path, dtype=torch.int32)
            tail = []
            for _ in range(first, end // block + 1):
                page = self.cache._allocate()
                allocated.add(page)
                tail.append(page)
            tables[:, node, :first + len(tail)] = torch.tensor(history + tail, dtype=torch.int32)

    def _verify_tree(self, slot, parents, ids, paths, edges):
        record = self.requests[slot.request.request_id]
        position = slot.position
        if record["slot"] != 0 or record["pages"].length != position:
            raise RuntimeError("Shared tree requires one synchronized committed prefix in slot zero")
        original = record["pages"]
        first, partial = divmod(position, self.cache.block_size)
        source = original.pages[first] if partial else 0
        allocated = set()
        try:
            started = monotonic_ns()
            self._pack_tree(position, parents, ids, paths, original, allocated)
            self.tree_stats["tree_setup_ns"] += monotonic_ns() - started

            started = monotonic_ns()
            inputs, *layout = self.tree_inputs
            self._worker_call("run", self.shared_tree_program, inputs, *self.banks[:TARGET_BANKS],
                              *layout, *self.resident[:4], self.tree_logits, self.tree_decisions,
                              len(ids), position, source, config=self.runconfig)
            self.tree_stats["tree_device_call_ns"] += monotonic_ns() - started
            self.spec_stats["verify_calls"] += 1
            self.tree_stats["tree_nodes"] += len(ids)
            decisions = self._merge_packed_decisions(self.tree_decisions, list(range(len(ids))), NODES)
            emitted, states = walk_tree(decisions, edges)
            served, _ = served_prefix(slot.request, slot.generated_count, emitted)
            if not served:
                raise RuntimeError("A tree step must commit at least the anchor")
            winner = states[len(served) - 1]
            self.spec_stats["verify_ns"] += monotonic_ns() - started

            started = monotonic_ns()
            if winner:
                self._clone_state(winner, 0)
            end = position + len(served)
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
        self._worker_call("run", self.vocab_reduce, logits, self.vocab_stats, config=self.runconfig)
        panels, normalizer = select_panels(self.vocab_stats.numpy(), count)
        self.vocab_panels[:, :count].numpy()[:] = panels
        self._worker_call("run", self.vocab_gather, logits, self.vocab_panels, count,
                          self.vocab_candidates, config=self.runconfig)
        return normalized_shortlist(panels, self.vocab_candidates[:, :count].float().numpy(), normalizer)

    def _trial_batch(self, slots, publish_outputs=None, *, prepared=None):
        if not self.use_shared_tree or len(slots) != 1 or slots[0].phase != "decode":
            return super()._trial_batch(slots, publish_outputs, prepared=prepared)
        slot, = slots
        count = candidate_count(self.settings, slot)
        if count == 0 or slot.request.sampling.temperature:
            return super()._trial_batch(slots, publish_outputs, prepared=prepared)

        self._propose([(slot, count)])
        started = monotonic_ns()
        tokens, scores = self._tree_shortlist(count)
        prefixes = ddtree_prefixes(tokens, scores, NODES)
        layout = tree_layout(prefixes, slot.token_ids[0])
        self.tree_stats["selection_ns"] += monotonic_ns() - started
        self.spec_stats["proposed"] += len(prefixes) - 1 - count
        return self._verify_tree(slot, *layout)
