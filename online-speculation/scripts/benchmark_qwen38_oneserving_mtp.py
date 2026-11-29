#!/usr/bin/env python3
"""Measure native OneServing MTP3 or a frozen full-layer Orthrus head."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from benchmark_qwen38_oneserving_tp2_online import finish_engine, load_pairs, run_pair, summarize


def verification_arm(value):
    try:
        candidates, chunk = map(int, value.split("/"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("use CANDIDATES/VERIFY_ROWS") from error
    if not 1 <= candidates <= 15 or chunk not in (1, 2, 4):
        raise argparse.ArgumentTypeError("use 1–15 candidates and 1, 2 or 4 verification rows")
    return candidates, chunk


def main(*, guard=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--orthrus-full-head", type=Path,
                        help="measure a frozen raw TP2 draft export in place of MTP3")
    parser.add_argument("--draft-width", type=int, default=8)
    parser.add_argument("--pack-k8-pairs", action="store_true",
                        help="also measure 8 dense rows per paired draft")
    parser.add_argument("--verification-arm", type=verification_arm, action="append",
                        help="measure CANDIDATES/VERIFY_ROWS, interleaved with AR and other arms")
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--temperature", type=float, default=1.0, choices=(0, 1))
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int, default=743)
    args = parser.parse_args()
    if not 0 < args.top_p <= 1 or (args.top_k is not None and args.top_k < 1):
        parser.error("sampling requires 0 < top-p <= 1 and positive top-k")
    arms = args.verification_arm or [(args.draft_width - 1, 4)]
    if (not 2 <= args.draft_width <= 16 or len(set(arms)) != len(arms)
            or any(n >= args.draft_width for n, _ in arms)):
        parser.error("use a draft width of 2–16 and distinct candidate budgets below that width")
    if (args.verification_arm or args.draft_width != 8 or args.pack_k8_pairs) and not args.orthrus_full_head:
        parser.error("verification arms and draft width require a frozen Orthrus head")
    if args.pack_k8_pairs and (args.temperature or args.draft_width > 8):
        parser.error("packed K8 audit requires greedy and draft width <=8")

    from pypto.runtime import configure_log
    from serving.distributed import SamplingParams, ServingConfig
    from serving.engine import InferenceEngine

    pairs = load_pairs(args.prompts)
    configure_log("warn")
    full_head = args.orthrus_full_head
    config = ServingConfig(args.model, (0, 1), max_model_len=512, max_num_batched_tokens=128,
                           max_num_seqs=2, speculative_tokens=0 if full_head else 3, prefix_cache=False,
                           long_prefill_token_threshold=4)
    engine = InferenceEngine(config)
    runner = engine.runner
    if full_head:
        from blockspec.pypto_qwen38.oneserving_tp2 import OrthrusTP2Runner

        runner = engine.runner = OrthrusTP2Runner(
            config, full_head, full_head=True, draft_batch_size=2,
            output_candidates=arms[0][0], draft_width=args.draft_width, gdn_valid_rows=True,
            verify_chunk_size=arms[0][1],
            compact_paired_rows=True, compact_single_rows=True,
            pack_k8_pairs=args.pack_k8_pairs, audit_row_layout=args.pack_k8_pairs,
            draft_convolution="parallel128", verify_restore="parallel",
            stochastic=bool(args.temperature), lazy_sampling=bool(args.temperature),
            kv_pages=32, ring_heap_min_mib=512, on_cache_event=engine._on_cache)
        engine.scheduler.runner = runner
    if guard is not None:
        original_admission = runner._check_memory_admission

        def admit():
            guard.close()
            original_admission()

        runner._check_memory_admission = admit
    if not full_head:
        native_batch = runner.run_batch
        runner.spec_stats["rounds"] = 0

        def run_batch(slots):
            output = native_batch(slots)
            runner.spec_stats["rounds"] += sum(slot.phase == "decode" for slot in slots)
            return output

        runner.run_batch = run_batch
    result = dict(completed=False, mode="orthrus_full_frozen" if full_head else "mtp3",
                  speculative_tokens=runner.output_candidates if full_head else 3, tp=2,
                  max_model_len=config.max_model_len, max_num_seqs=config.max_num_seqs,
                  max_num_batched_tokens=config.max_num_batched_tokens,
                  prefill_cap=config.long_prefill_token_threshold, prefix_cache=config.prefix_cache,
                  kv_pages=runner.pool_blocks, temperature=args.temperature, top_p=args.top_p,
                  top_k=args.top_k, seed=args.seed, requests=2 * len(pairs),
                  output_tokens_per_request=args.tokens, stop_on_eos=False,
                  prompts_sha256=hashlib.sha256(args.prompts.read_bytes()).hexdigest())
    if full_head:
        result["draft_width"] = args.draft_width
        result["paired_physical_rows"] = 16
        result["verify_chunk_size"] = arms[0][1]
        result["head_shard_sha256"] = [item["sha256"] for item in runner.head["rank_files"]]

    def persist():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(args.output)

    def issue(pair, index):
        sampling = [SamplingParams(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                                  seed=args.seed + 2 * index + rank) for rank in range(len(pair))]
        return run_pair(engine, pair, args.tokens, sampling=sampling)

    try:
        persist()
        started = time.monotonic()
        engine.start()
        result["startup_seconds"] = time.monotonic() - started
        persist()
        if full_head:
            layouts = {False: runner.orthrus_pair}
            if args.pack_k8_pairs:
                issue(pairs[0], 0)
                result["row_layout_audits"] = runner.row_layout_audits
                if not runner.row_layout_audits:
                    raise RuntimeError("packed K8 validation did not exercise batched draft")
                runner.audit_row_layout = False
                layouts = {False: runner.reference_orthrus_pair, True: runner.orthrus_pair}
            variants = {(0, 4, False): []}
            variants.update({(*arm, packed): [] for arm in arms for packed in layouts})

            def issue_arm(arm, pair, index):
                runner.output_candidates, runner.verify_chunk_size, packed = arm
                runner.orthrus_pair = layouts[packed]
                return issue(pair, index)

            order = list(variants)
            for arm in order:
                issue_arm(arm, pairs[0], 0)
        else:
            issue(pairs[0], 0)
        rows = []
        previous = time.monotonic()
        for index, pair in enumerate(pairs):
            if full_head:
                offset = index % len(order)
                for arm in order[offset:] + order[:offset]:
                    variants[arm].append(issue_arm(arm, pair, index))
                result["measured_pairs"] = index + 1
                persist()
            else:
                row = issue(pair, index)
                finished = time.monotonic()
                row["seconds"] = finished - previous
                previous = finished
                rows.append(row)
        if full_head:
            result["ar"] = dict(stream=summarize(variants[0, 4, False]), rows=variants[0, 4, False])
            runs, packed_runs = {}, {}
            for (candidates, chunk, packed), samples in variants.items():
                if not candidates:
                    continue
                if args.temperature == 0 and [row["tokens"] for row in samples] != [
                        row["tokens"] for row in result["ar"]["rows"]]:
                    raise RuntimeError(f"candidate budget {candidates}/{chunk} changed greedy output")
                group = packed_runs if packed else runs
                group[f"{candidates}/{chunk}"] = dict(stream=summarize(samples), rows=samples)
            result.update(runs[f"{arms[0][0]}/{arms[0][1]}"])
            if args.verification_arm:
                result["verification_arms"] = runs
            if args.pack_k8_pairs:
                result["packed_pair_arms"] = packed_runs
                result["packed_pair_physical_rows"] = 8
        else:
            result.update(stream=summarize(rows), rows=rows)
        if result["stream"]["stats"]["proposed"] <= 0:
            raise RuntimeError("no draft candidates were proposed")
        result["completed"] = True
    except BaseException as error:
        result["error"] = repr(error)
        raise
    finally:
        finish_engine(engine, result, persist)


if __name__ == "__main__":
    main()
