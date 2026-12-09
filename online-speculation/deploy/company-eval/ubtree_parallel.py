"""Compare ordinary K16 with two continuation lanes in one TP2 verifier call."""

import asyncio
from collections import Counter
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from time import monotonic_ns
from types import SimpleNamespace

import torch

from benchmark import atomic_json, benchmark_client, digest, stream_request
from serving.kv_cache import KVCache, RequestPages
from serving.orthrus.runner import OrthrusRunner, candidate_count
from serving.orthrus.verification import served_prefix
from ubtree_copy_state import copy_state_host
from ubtree_probe import CODE_DATASETS, DATASETS, first_rejection, saved_cases
from ubtree_search import ddtree_prefixes, oracle_committed, packed_paths, select_verified
from ubtree_topk import PANEL, PANELS, ROWS, TOP, VOCAB, vocab_gather_panels_host, vocab_panel_max_host

ROW_BUDGET = 16
LINEAR_CAPS = {"linear_rows_4": 4, "linear_rows_6": 6, "linear_rows_8": 8}
DDTREE_BUDGETS = (8, 16, 32)


class ParallelTreeRunner(OrthrusRunner):
    """Reserve one private lane while the scheduler still serves a single request."""

    def __init__(self, config, on_cache_event=None):
        super().__init__(config, on_cache_event=on_cache_event)
        if (config.max_num_seqs, config.draft_width, config.orthrus_verify_rows, config.orthrus_online_layers) != (1, 16, 16, 0):
            raise ValueError("Parallel branch trials require one fixed K16 greedy request")
        self.parallel = False
        self.linear_row_cap = None
        self.linear_verify_full = False
        self.compact_shortlist = True
        self.adaptive_gate = True
        self.selector = None
        self.capture = False
        self.trace_rows = []
        self.current_trace = None
        self.ddtree_reference = None
        self.ddtree_round = None
        self.ddtree_stats = {budget: Counter() for budget in DDTREE_BUDGETS}
        self.tree_stats = Counter()
        # The fork shares all committed pages except a copy-on-write tail.
        # Its at most eight input rows can also cross into one new page.
        self.pool_blocks += 2
        self.cache = KVCache(self.cache.namespace, self.pool_blocks, config.max_model_len,
                             self.cache.block_size, on_event=on_cache_event)
        capacity = 2 * 15 * VOCAB
        self._host_slabs["orthrus_sampling_logits"] = torch.empty(
            capacity, dtype=torch.bfloat16).share_memory_()
        self.tree_hidden_host = torch.empty((15, 5120), dtype=torch.bfloat16).share_memory_()
        self.tree_panel_scores = torch.empty((2, PANELS, ROWS), dtype=torch.float32).share_memory_()
        self.tree_panel_ids = torch.empty((2, ROWS, TOP), dtype=torch.int32).share_memory_()
        self.tree_panel_logits = torch.empty((2, ROWS, TOP * PANEL), dtype=torch.bfloat16).share_memory_()

    def compile_programs(self):
        programs = super().compile_programs()
        meta = lambda shape, dtype: torch.empty((2, *shape), device="meta", dtype=dtype)
        resident = self.state_specs[:2]
        self.copy_tree_state = copy_state_host.compile(
            meta((32,), torch.int32), *(meta(shape, dtype) for shape, dtype in resident),
            config=self.runconfig)
        logits = meta((ROWS, VOCAB), torch.bfloat16)
        self.max_tree_panels = vocab_panel_max_host.compile(
            logits, torch.empty_like(self.tree_panel_scores, device="meta"), config=self.runconfig)
        self.gather_tree_panels = vocab_gather_panels_host.compile(
            logits, torch.empty_like(self.tree_panel_ids, device="meta"), 7,
            torch.empty_like(self.tree_panel_logits, device="meta"), config=self.runconfig)
        return [*programs, self.copy_tree_state, self.max_tree_panels, self.gather_tree_panels]

    def _clone_state(self, source, destination):
        started = monotonic_ns()
        self.control_ids[:, :2] = torch.tensor([source, destination], dtype=torch.int32)
        self._worker_call("run", self.copy_tree_state, self.control_ids, *self.resident[:2],
                          config=self.runconfig)
        self.tree_stats["state_copy_ns"] += monotonic_ns() - started

    def _draft_features(self, depth):
        features = self.tree_hidden_host[:depth]
        hidden = self.draft_output[1][0]
        self._worker_call("copy_from", features.data_ptr(), hidden.shards[0].data_ptr,
                          features.nbytes, worker_id=0)
        return features

    def _draft_candidates(self, depth):
        logits = self.draft_output[1][1][0]
        if not self.compact_shortlist:
            return torch.topk(self._read_sampling_logits(logits, 0, depth), TOP, dim=-1)
        self._worker_call("run", self.max_tree_panels, logits, self.tree_panel_scores, config=self.runconfig)
        maxima = self.tree_panel_scores[:, :, :depth].transpose(1, 2)
        panels = maxima.topk(TOP, dim=-1).indices
        self.tree_panel_ids[:, :depth].copy_(panels)
        self._worker_call("run", self.gather_tree_panels, logits, self.tree_panel_ids, depth,
                          self.tree_panel_logits, config=self.runconfig)
        flat = self.tree_panel_logits[:, :depth].transpose(0, 1).reshape(depth, 2 * TOP * PANEL)
        values, offsets = flat.topk(TOP, dim=-1)
        panel_index = offsets // PANEL
        selected_panels = panels.transpose(0, 1).reshape(depth, 2 * TOP).gather(1, panel_index)
        indices = panel_index // TOP * VOCAB + selected_panels * PANEL + offsets % PANEL
        return SimpleNamespace(values=values, indices=indices)

    def _propose(self, requests, *, feedback_index=None, logit_buffer=0):
        proposals = super()._propose(requests, feedback_index=feedback_index, logit_buffer=logit_buffer)
        if self.capture:
            (slot, count), = requests
            top = self._draft_candidates(count)
            self.current_trace = (slot.position, top, self._draft_features(count).clone(), [])
        if self.ddtree_reference is not None:
            (slot, count), = requests
            # Normalization uses the full vocabulary. Renormalizing only the
            # shortlist would change priorities across different tree depths.
            logits = self._read_sampling_logits(self.draft_output[1][1][0], 0, count).float()
            values, ids = logits.topk(max(DDTREE_BUDGETS) - 1, dim=-1)
            log_probs = values - logits.logsumexp(dim=-1, keepdim=True)
            remaining = self.ddtree_reference[slot.generated_count:slot.generated_count + count + 1]
            tree = ddtree_prefixes(ids.tolist(), log_probs.tolist(), max(DDTREE_BUDGETS))
            self.ddtree_round = (remaining, tree)
        return proposals

    def _execute(self, kind, slots, sequences, positions, previous=None, snapshot_mode=0, fused=False):
        started = monotonic_ns()
        execution = super()._execute(kind, slots, sequences, positions, previous, snapshot_mode, fused)
        if kind == "target" and slots[0].phase == "decode":
            total = sum(map(len, sequences))
            self.tree_stats[f"target_calls_rows_{total}"] += 1
            self.tree_stats[f"target_ns_rows_{total}"] += monotonic_ns() - started
        if kind == "target" and self.current_trace is not None:
            position, top, hidden, labels = self.current_trace
            offset = positions[0] - position
            rows = min(len(sequences[0]), len(top.indices) - offset)
            if rows > 0:
                sl = slice(offset, offset + rows)
                logits = self.outputs[self._last_layout["output_key"]][1]
                teacher = self._read_sampling_logits(logits, 0, rows)
                labels.append(dict(hidden=hidden[sl], depth=torch.arange(offset, offset + rows),
                                   predecessor=torch.tensor(sequences[0][:rows]), ids=top.indices[sl],
                                   draft_logits=top.values[sl], teacher_logits=teacher.gather(1, top.indices[sl])))
        return execution

    def _propose_tree(self, slot, count):
        proposals = self._propose([(slot, count)])
        started = monotonic_ns()
        depth = count if self.adaptive_gate else min(count, ROW_BUDGET // 2 - 1)
        top = self._draft_candidates(depth)
        edges = None
        if self.selector is not None:
            with torch.no_grad():
                edges = self.selector(self._draft_features(depth).float(), slot.token_ids[0],
                                      top.indices, top.values).tolist()
        baseline = proposals[0][0] if self.adaptive_gate else None
        paths = packed_paths(top.indices.tolist(), top.values.tolist(), ROW_BUDGET,
                             edge_scores=edges, baseline=baseline)
        self.tree_stats["selection_ns"] += monotonic_ns() - started
        return proposals, paths

    def _fork(self, slot):
        original = self.requests[slot.request.request_id]
        private_slot = 1
        anchor = slot.position
        source = original["pages"]
        blocks = (anchor + self.cache.block_size - 1) // self.cache.block_size
        pages = RequestPages(source.pages[:blocks].copy(), anchor)
        request = replace(slot.request, request_id=slot.request.request_id + ":branch")
        for page in pages.pages:
            self.cache._retain(page)
        self._resident_generations[private_slot] += 1
        self.requests[request.request_id] = {
            "slot": private_slot, "pages": pages, "resident_generation": self._resident_generations[private_slot],
        }
        self.tables[:, private_slot].copy_(self.cache.table(pages))
        return replace(slot, request=request)

    def _finish_fork(self, original, fork, override):
        self._resident_generations[1] += 1
        branch = self.requests.pop(fork.request.request_id)
        if override:
            target = self.requests[original.request.request_id]
            self.cache.release(target["pages"])
            target["pages"] = branch["pages"]
            target["draft_page_count"] = len(branch["pages"].pages)
            self.tables[:, target["slot"]].copy_(self.tables[:, 1])
        else:
            self.cache.release(branch["pages"])
        self.tables[:, 1].zero_()

    def _verify_parallel(self, slot, paths):
        anchor = slot.position
        fork = self._fork(slot)
        lanes = (slot, fork)
        original = self.requests[slot.request.request_id]
        commit_fork = False
        try:
            self._clone_state(original["slot"], 1)
            chunks = [list(slot.token_ids) + list(path) for path in paths]
            if sum(map(len, chunks)) > ROW_BUDGET or any(len(chunk) > 8 for chunk in chunks):
                raise ValueError("Branch rows exceed the packed verifier budget")
            # Copy the branch's shared partial page first, before writing the original.
            self._reserve(fork, anchor + len(chunks[1]))
            self._reserve(slot, anchor + len(chunks[0]))
            started = monotonic_ns()
            batch, _ = self._execute("target", lanes, chunks, [anchor, anchor], snapshot_mode=2)
            self.spec_stats["verify_ns"] += monotonic_ns() - started
            self.spec_stats["verify_calls"] += 1
            decisions = [[self._verify_distribution(batch, lane, row, item.request)
                          for row in range(len(chunk))]
                         for lane, (item, chunk) in enumerate(zip(lanes, chunks, strict=True))]
            winner, outputs = select_verified(chunks, decisions)
            served, _ = served_prefix(slot.request, slot.generated_count, outputs)
            # With the inline path, the device already restored the winning lane
            # to the accepted prefix. A shorter served prefix can still need restore.
            inline = self._last_layout.get("inline_restore_counts")
            verified = len(outputs)
            if inline is not None and inline[winner] != verified:
                raise RuntimeError("Packed tree disagrees with device rollback")
            restored = len(chunks[winner]) if inline is None else verified
            winner_record = self.requests[lanes[winner].request.request_id]
            if len(served) < restored:
                started = monotonic_ns()
                self.control_ids.fill_(-1)
                self.control_values.fill_(-1)
                self.control_ids[:, 0] = winner_record["slot"]
                self.control_values[:, 0] = len(served)
                self._worker_call("run", self.orthrus_restore_wide, self.control_ids, self.control_values,
                                  self.resident[4], self.resident[5], self.resident[0], self.resident[1],
                                  1, config=self.runconfig)
                self.spec_stats["restore_ns"] += monotonic_ns() - started
            self.cache.commit(winner_record["pages"], anchor + len(served))
            if winner:
                self._clone_state(1, original["slot"])
                commit_fork = True
            original["previous_draft_acceptance"] = min(len(served), len(outputs) - 1)
            self.tree_stats["fork_rounds"] += 1
            self.tree_stats["alternate_wins"] += bool(winner)
            self.tree_stats["verified_rows"] += sum(map(len, chunks))
            self.tree_stats["accepted_tokens"] += min(len(served), len(outputs) - 1)
            return [served]
        finally:
            self._finish_fork(slot, fork, commit_fork)

    def _run_batch(self, slots, publish_outputs=None, *, prepared=None):
        self.ddtree_round = None
        emitted = self._trial_batch(slots, publish_outputs, prepared=prepared)
        if len(slots) == 1 and slots[0].phase == "decode":
            self.tree_stats["decode_steps"] += 1
            self.tree_stats["committed_decode_tokens"] += len(emitted[0])
        if self.ddtree_round is not None:
            remaining, tree = self.ddtree_round
            produced = emitted[0]
            if len(produced) <= len(remaining) and list(produced) == remaining[:len(produced)]:
                for budget, counts in self.ddtree_stats.items():
                    committed = oracle_committed(tree[:budget], remaining)
                    counts.update(rounds=1, linear_committed=len(produced), tree_committed=committed,
                                  better_rounds=int(committed > len(produced)), worse_rounds=int(committed < len(produced)))
        return emitted

    def _use_sixteen_rows(self, previous_accepted, offset):
        return self.linear_verify_full or super()._use_sixteen_rows(previous_accepted, offset)

    def _trial_batch(self, slots, publish_outputs=None, *, prepared=None):
        self.current_trace = None
        if self.linear_row_cap is not None and len(slots) == 1 and slots[0].phase == "decode":
            slot = slots[0]
            count = candidate_count(self.settings, slot)
            if count >= self.linear_row_cap and not slot.request.sampling.temperature:
                (guesses, _), = self._propose([(slot, count)])
                prepared = [(guesses[:self.linear_row_cap - 1], None)]
        if not self.parallel or len(slots) != 1 or slots[0].phase != "decode":
            emitted = super()._run_batch(slots, publish_outputs, prepared=prepared)
            if self.current_trace is not None:
                # Only the accepted inputs, including the input that predicts
                # the correction, belong to the sampled target trajectory.
                remaining = len(emitted[0])
                for block in self.current_trace[3]:
                    if remaining <= 0:
                        break
                    self.trace_rows.append({key: values[:remaining] for key, values in block.items()})
                    remaining -= len(block["depth"])
            return emitted
        slot, = slots
        count = candidate_count(self.settings, slot)
        if count < 3 or slot.request.sampling.temperature:
            return super()._run_batch(slots, publish_outputs, prepared=prepared)
        proposals, paths = self._propose_tree(slot, count)
        if paths is None:
            # The draft already ran. Its original full proposal is used by the
            # ordinary verifier without a second draft or a truncated chain.
            return super()._run_batch(slots, publish_outputs, prepared=proposals)
        return self._verify_parallel(slot, paths)


async def measure(engine, config, args, report, workload, result, output, selector):
    from serving.api import app

    app.state.engine = engine
    runner = engine.runner
    shared_tree = getattr(args, "ddtree32", False)
    arms = ("linear", "parallel_unigram")
    if shared_tree:
        arms = ("linear_16_one_pass", "adaptive16" if args.ddtree_adaptive else "ddtree32")
        if args.ddtree_exact:
            arms += ("adaptive16_exact",)
        if args.ddtree_compare_16:
            arms += (("ddtree16", "ddtree32") if args.ddtree_adaptive else ("ddtree16",))
    elif args.ubtree_suite:
        arms = ("linear", "linear_16_one_pass", *LINEAR_CAPS, "parallel_unigram")
    elif args.ubtree_linear_sweep:
        arms = ("linear", *LINEAR_CAPS, "linear_16_one_pass")
    elif selector is not None:
        arms += ("parallel_bigram",)

    def use_arm(arm):
        if shared_tree:
            runner.use_shared_tree = arm in ("ddtree32", "ddtree16")
            runner.gate_active = arm.startswith("adaptive16")
            runner.gate_exact = arm == "adaptive16_exact"
            runner.tree_budget = 16 if runner.gate_active or arm == "ddtree16" else 32
        runner.parallel = arm.startswith("parallel_")
        runner.linear_row_cap = LINEAR_CAPS.get(arm)
        runner.linear_verify_full = arm == "linear_16_one_pass" or arm.startswith("adaptive16")
        runner.selector = selector if arm == "parallel_bigram" else None

    async with benchmark_client(app, 1, True) as client:
        domains = DATASETS if args.ddtree_adaptive else CODE_DATASETS
        for domain, cases in saved_cases(args, report, workload, domains):
            totals = {name: Counter() for name in arms}
            replay_totals = Counter()
            records = dict(requests=0, matched_requests=0, matched_output_tokens=0,
                           mismatches=dict.fromkeys(arms, 0), first_mismatch={}, policies={})
            if args.ubtree_suite:
                coverage = {budget: Counter() for budget in DDTREE_BUDGETS}
                records["ddtree"] = dict(matched_requests=0, mismatches=0, budgets={})
            result["datasets"][domain] = records
            warmup = cases[0][0]
            for arm in arms:
                use_arm(arm)
                gate_gap = runner.gate_gap if args.ddtree_adaptive else None
                if arm.startswith("adaptive16"):
                    runner.gate_gap = float("inf")
                try:
                    await stream_request(client, warmup, {"model": config.served_model_name,
                        "prompt": warmup["tokens"], "temperature": 0, "max_tokens": min(32, args.max_tokens)})
                finally:
                    if args.ddtree_adaptive:
                        runner.gate_gap = gate_gap
            for i, (case, truth) in enumerate(cases):
                samples = {}
                start = i % len(arms)
                for arm in arms[start:] + arms[:start]:
                    use_arm(arm)
                    runner.tree_stats.clear()
                    counters = runner.spec_stats
                    fields = ("rounds", "draft_ns", "verify_ns", "verify_calls", "restore_ns")
                    before = {name: counters[name] for name in fields}
                    started = monotonic_ns()
                    sample = await stream_request(client, case, {
                        "model": config.served_model_name, "prompt": case["tokens"],
                        "temperature": 0, "max_tokens": args.max_tokens,
                    })
                    elapsed = monotonic_ns() - started
                    if sample["tokens"] == truth:
                        samples[arm] = dict(runner.tree_stats, wall_ns=elapsed, **{
                            name: counters[name] - before[name] for name in fields})
                    else:
                        records["mismatches"][arm] += 1
                        mismatch = first_rejection(truth, sample["tokens"])
                        records["first_mismatch"].setdefault(arm, dict(id=case["id"], token_index=mismatch
                            if mismatch is not None else min(len(truth), len(sample["tokens"]))))
                records["requests"] += 1
                if len(samples) == len(arms):
                    records["matched_requests"] += 1
                    records["matched_output_tokens"] += len(truth)
                    for arm, counts in samples.items():
                        totals[arm].update(counts)
                records["policies"] = {arm: dict(counts) for arm, counts in totals.items()}
                for counts in records["policies"].values():
                    if counts:
                        counts["e2e_tok_s"] = records["matched_output_tokens"] * 1e9 / counts["wall_ns"]
                        counts["tokens_per_round"] = counts.get("committed_decode_tokens", 0) / max(counts.get("decode_steps", 0), 1)
                if args.ubtree_suite:
                    use_arm("linear")
                    runner.ddtree_reference = truth
                    for counts in runner.ddtree_stats.values():
                        counts.clear()
                    try:
                        sample = await stream_request(client, case, {"model": config.served_model_name,
                            "prompt": case["tokens"], "temperature": 0, "max_tokens": args.max_tokens})
                    finally:
                        runner.ddtree_reference = None
                    if sample["tokens"] == truth:
                        records["ddtree"]["matched_requests"] += 1
                        for budget, counts in runner.ddtree_stats.items():
                            coverage[budget].update(counts)
                    else:
                        records["ddtree"]["mismatches"] += 1
                    records["ddtree"]["budgets"] = {budget: dict(counts) for budget, counts in coverage.items()}
                if args.ddtree_adaptive:
                    use_arm("linear_16_one_pass")
                    runner.tree_stats.clear()
                    runner.gate_reference = truth
                    try:
                        sample = await stream_request(client, case, {"model": config.served_model_name,
                            "prompt": case["tokens"], "temperature": 0, "max_tokens": args.max_tokens})
                    finally:
                        runner.gate_reference = None
                    if sample["tokens"] == truth:
                        replay_totals.update({k: v for k, v in runner.tree_stats.items() if k.startswith("gate_")})
                        replay_totals["matched_requests"] += 1
                    records["gate_replay"] = dict(replay_totals)
                atomic_json(output, result)
                print(f"Branch benchmark {domain}: {records['requests']}/{len(cases)} requests", flush=True)


async def capture_training(engine, config, args, report, workload):
    from serving.api import app

    app.state.engine = engine
    runner = engine.runner
    runner.parallel = False
    runner.linear_row_cap = None
    runner.linear_verify_full = False
    runner.selector = None
    runner.capture = True
    evaluated = {tuple(row["tokens"]) for row in workload["stream"]}
    prompts = [json.loads(line) for line in args.ubtree_training_prompts.read_text().splitlines() if line.strip()]
    if not prompts or any(tuple(row["tokens"]) in evaluated for row in prompts):
        raise ValueError("Supply an independent, nonempty JSONL training prompt list")
    if any(not row["tokens"] or len(row["tokens"]) + 256 > args.context for row in prompts):
        raise ValueError("Training prompt tokens must leave 256 positions available")
    rows = []
    count = 0
    async with benchmark_client(app, 1, True) as client:
        for index, row in enumerate(prompts):
            runner.trace_rows.clear()
            case = {"id": f"ubtree-teacher-{index}", "tokens": row["tokens"]}
            await stream_request(client, case, {"model": config.served_model_name,
                "prompt": row["tokens"], "temperature": 1, "max_tokens": 256, "seed": args.seed + index})
            for block in runner.trace_rows:
                rows.append(dict(block, trajectory=torch.full_like(block["depth"], index)))
            count += sum(len(item["depth"]) for item in runner.trace_rows)
            print(f"UBTree teacher trace {index + 1}/{len(prompts)}, rows {count}", flush=True)
            if count >= 8192:
                break
    if not rows:
        raise RuntimeError("No target-supervised draft rows were captured")
    tensors = {key: torch.cat([row[key] for row in rows])[:8192] for key in rows[0]}
    torch.save(dict(head_hashes=report["head_hashes"], rows=tensors), args.output / "ubtree_teacher.pt")


def run_parallel(config, args, report, workload):
    from serving.engine import InferenceEngine
    from serving.orthrus import runner as runner_module

    selector = None
    if args.ubtree_selector:
        from ubtree_selector import load_selector

        selector = load_selector(args.ubtree_selector, report["head_hashes"])
    output = args.output / "ubtree_parallel.json"
    mode = "teacher_trace" if args.ubtree_training_prompts else "linear_sweep" if args.ubtree_linear_sweep else "greedy_benchmark"
    runner_class = ParallelTreeRunner
    shared_tree = getattr(args, "ddtree32", False)
    if shared_tree:
        from ubtree_verify import SharedTreeRunner

        runner_class = partial(SharedTreeRunner, compare_16=args.ddtree_compare_16,
                               adaptive=args.ddtree_adaptive, exact=args.ddtree_exact, gate_gap=args.ddtree_max_gap)
        mode = "ddtree-adaptive" if args.ddtree_adaptive else "ddtree32"
        output = args.output / f"{mode}.json"
    elif args.ubtree_suite:
        mode = "suite"
    result = dict(complete=False, context=args.context, max_tokens=args.max_tokens, packed_row_budget=ROW_BUDGET, mode=mode,
                  source_pins=report["source_pins"], head_hashes=report["head_hashes"],
                  baseline=report["reused_baseline"], datasets={})
    if shared_tree:
        result["tree_node_budget"] = 32
        result["tree_node_budgets"] = [32, 16] if args.ddtree_compare_16 else [32]
        if args.ddtree_adaptive:
            result["tree_node_budget"] = 16
            result["tree_node_budgets"] = [16, 32] if args.ddtree_compare_16 else [16]
            result["adaptive_max_gap"] = args.ddtree_max_gap
            result["adaptive_exact"] = args.ddtree_exact
        result["physical_devices"] = report["physical_devices"]
        result["verifier_hashes"] = {
            name: digest(Path(__file__).with_name(name))
            for name in ("ubtree_verify.py", "ubtree_verify_kernel.py", "ubtree_attention.py",
                         "ubtree_copy_state.py", "ubtree_vocab.py", "ubtree_search.py")
        }
        del result["packed_row_budget"]
    atomic_json(output, result)
    original_class = runner_module.OrthrusRunner
    runner_module.OrthrusRunner = runner_class
    try:
        engine = InferenceEngine(config)
    finally:
        runner_module.OrthrusRunner = original_class
    try:
        engine.start()
        if args.ubtree_training_prompts:
            asyncio.run(capture_training(engine, config, args, report, workload))
        else:
            asyncio.run(measure(engine, config, args, report, workload, result, output, selector))
    finally:
        engine.stop()
    result["complete"] = True
    atomic_json(output, result)
    if args.ubtree_suite or shared_tree:
        summary = args.output / (f"{mode}.md" if shared_tree else "ubtree_summary.md")
        write_suite_summary(summary, result["datasets"], shared_tree=shared_tree)
        print(f"Branch benchmark complete: {summary}", flush=True)


def write_suite_summary(path, datasets, shared_tree=False):
    lines = ["# Orthrus K16 线性与分支评测", "", "## 实机吞吐", "",
             "| 数据集 | 策略 | tok/s | 相对普通 K16 | 主模型验证次数 | 每轮产出 | AR 分叉 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    if shared_tree:
        lines[0] = "# Orthrus 单次 K16 与 DDTree"
        lines[4] = lines[4].replace("普通 K16", "单次 K16").rstrip() + (
            " 起草 ms/轮 | 筛选与建树 ms/轮 | 尾页准备 ms/轮 | 验证前向 ms/次 | 状态提交 ms/轮 | 开树轮数 |")
        lines[5] += " ---: | ---: | ---: | ---: | ---: | ---: |"
        lines[4:4] = ["吞吐计入 prefill。尾页准备计主机构造页表的时间。"
                      "验证前向按 decode 阶段的主模型调用计时。", ""]
    for domain, data in datasets.items():
        baseline = data["policies"]["linear_16_one_pass" if shared_tree else "linear"].get("e2e_tok_s")
        for policy, row in data["policies"].items():
            speed = row.get("e2e_tok_s")
            timing = (f"{speed:.2f} | {100 * (speed / baseline - 1):+.2f}% | "
                      f"{row['verify_calls']} | {row['tokens_per_round']:.2f}") if speed else "— | — | — | —"
            row_text = f"| {domain} | {policy} | {timing} | {data['mismatches'][policy]} |"
            if shared_tree:
                rounds = row.get("decode_steps", 0)
                selection = row.get("selection_ns", 0) + row.get("gate_ns", 0)
                phase = [f"{value / rounds / 1e6:.2f}" if rounds else "—"
                         for value in (row.get("draft_ns", 0), selection, row.get("tree_setup_ns", 0), row.get("restore_ns", 0))]
                calls = sum(value for key, value in row.items() if key.startswith("target_calls_rows_"))
                target_ns = sum(value for key, value in row.items() if key.startswith("target_ns_rows_"))
                phase.insert(3, f"{target_ns / calls / 1e6:.2f}" if calls else "—")
                row_text += " " + " | ".join(phase) + f" | {row.get('tree_calls', 0)} |"
            lines.append(row_text)
    if shared_tree:
        if any("gate_replay" in data for data in datasets.values()):
            from ubtree_verify import GATE_GAPS

            lines.extend(["", "## 在线性前缀上的回放", "",
                          "回放使用 AR 序列计算覆盖差，独立于实机计时。", "",
                          "| 数据集 | 次选来源 | Logit 分差上限 | 可检查轮数 | 触发轮数 | 多产出 token | 多产出轮数 | 少产出轮数 |",
                          "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
            for domain, data in datasets.items():
                replay = data["gate_replay"]
                kinds = (("跨 rank", ""),)
                if "adaptive16_exact" in data["policies"]:
                    kinds += (("全词表", "exact_"),)
                for label, kind in kinds:
                    for gap in GATE_GAPS:
                        values = [replay.get(f"gate_replay_{kind}{key}_{gap}", 0)
                                  for key in ("checks", "extra", "wins", "losses")]
                        lines.append(f"| {domain} | {label} | {gap} | {replay.get('gate_checks', 0)} | "
                                     + " | ".join(map(str, values)) + " |")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    lines.extend(["", "## DDTree 在相同前缀上的额外覆盖", "",
                  "节点数含 anchor。回放沿普通 K16 的实际起草前缀，使用保存的 AR 序列核对覆盖长度。", "",
                  "| 数据集 | 节点预算 | 起草轮数 | 普通 K16 每轮产出 | DDTree 每轮覆盖 | 差值 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for domain, data in datasets.items():
        for budget, row in data["ddtree"]["budgets"].items():
            rounds = row.get("rounds", 0)
            if rounds:
                linear = row["linear_committed"] / rounds
                covered = row["tree_committed"] / rounds
                lines.append(f"| {domain} | {budget} | {rounds} | {linear:.3f} | {covered:.3f} | {covered - linear:+.3f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
