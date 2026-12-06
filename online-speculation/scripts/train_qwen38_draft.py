#!/usr/bin/env python3
"""Offline Qwen draft distillation on the native TP-sharded backbone."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean
import time

from run_qwen38_vllm import arguments, native_options, prepare_runtime_environment, speculative_options


def sample_window(stream, block_size, torch, *, has_features=False):
    tokens, candidates = stream.batch_with_anchor_candidates(1, block_size)
    choices = candidates[0]
    if has_features:
        choices = choices[choices > 0]
        if not len(choices):
            raise ValueError("feature-conditioned samples require a nonempty history")
    anchor = int(choices[int(torch.randint(len(choices), (), generator=stream.rng))])
    return tokens[0], anchor


def validate(llm, probes, candidates, width):
    results = []
    for tokens, anchor in probes:
        ranks = llm.collective_rpc("orthrus_offline_probe", args=(tokens, anchor, candidates, width))
        sample = ranks[0]
        if any(row["accepted_candidates"] != sample["accepted_candidates"]
               or abs(row["kl"] - sample["kl"]) > 1e-5 for row in ranks):
            raise RuntimeError("offline validation differs across TP ranks")
        results.append(sample)
    return {"kl": mean(row["kl"] for row in results),
            "accepted_candidates": mean(row["accepted_candidates"] for row in results),
            "prefix_survival": [mean(row["accepted_candidates"] >= i for row in results)
                                for i in range(1, candidates + 1)],
            "probes": len(results), "candidates": candidates, "width": width}


def main():
    prepare_runtime_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="tokenized JSONL: input_ids, optional anchor_ranges")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--fit-width", type=int, help="logical draft width for fitting and validation")
    parser.add_argument("--shallow-layers", type=int, choices=(8, 16, 24, 32))
    parser.add_argument("--mix-deep-feature", action="store_true",
                        help="Mix the pre-normalization target output into the captured boundary")
    parser.add_argument("--position-decay", type=float, default=1.0,
                        help="geometric loss weight for later draft positions")
    parser.add_argument("--teacher-top1-weight", type=float, default=0.0,
                        help="fraction of the offline loss assigned to teacher top-1 cross entropy")
    parser.add_argument("--nemotron-lk", action="store_true",
                        help="use the Nemotron Top-200 LK + CE offline objective")
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--audit", action="store_true", help="hash frozen target and draft before/after fitting")
    parser.add_argument("--timing", action="store_true", help="measure synchronized update phases in validation workers")
    parser.add_argument("--validation", type=Path, help="disjoint tokenized JSONL for fixed validation probes")
    parser.add_argument("--validation-count", type=int, default=48)
    parser.add_argument("--validation-every", type=int, default=64)
    parser.add_argument("--probe-candidates", type=int, default=7)
    parser.add_argument("--min-steps", type=int, default=256)
    parser.add_argument("--patience", type=int, default=4, help="validation intervals without material improvement")
    args = arguments(parser, defaults=dict(optimizer_device="cpu", checkpoint_layers=True))
    width = args.block_size if args.fit_width is None else args.fit_width
    if (args.online or args.steps < 1 or not 2 <= width <= args.block_size
            or not width <= args.sequence_length <= args.max_model_len):
        parser.error("offline fitting requires positive steps and 2 <= fit_width <= block_size within the sequence window")
    if not 0 < args.position_decay <= 1:
        parser.error("position decay must be in (0, 1]")
    if not 0 <= args.teacher_top1_weight <= 1 or (args.teacher_top1_weight
            and args.training_loss_backend != "gathered"):
        parser.error("top-1 weight must be in [0, 1] and use the gathered loss backend")
    if args.mix_deep_feature and not args.shallow_layers:
        parser.error("deep feature mixing requires shallow fitting")
    if args.nemotron_lk and (args.teacher_top1_weight or args.training_loss_backend != "gathered"):
        parser.error("Nemotron LK requires the gathered backend without extra top-1 CE")
    if args.validation and (min(args.validation_count, args.validation_every, args.min_steps, args.patience) < 1
                            or not 1 <= args.probe_candidates < width
                            or args.min_steps > args.steps or args.validation_every > args.steps):
        parser.error("invalid fixed-probe or early stopping schedule")
    args.output.mkdir(parents=True, exist_ok=False)

    import torch
    from transformers import AutoConfig
    from vllm import LLM
    from blockspec.parallel.fitting import TokenDataset, BatchStream

    config = AutoConfig.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    text = getattr(config, "text_config", config)
    if args.shallow_layers and (text.num_hidden_layers != 64 or width != 8 or args.probe_candidates != 7):
        parser.error("shallow fitting requires the 64-layer backbone, K8 and seven candidates")
    layers = args.shallow_layers or text.num_hidden_layers
    expected_layers = list(range(text.num_hidden_layers - layers, text.num_hidden_layers))
    dataset = TokenDataset(args.data, text.vocab_size, args.sequence_length)
    stream = BatchStream(dataset, args.seed)
    probes = []
    validation_dataset = None
    if args.validation:
        validation_dataset = TokenDataset(args.validation, text.vocab_size, args.sequence_length)
        if validation_dataset.fingerprint == dataset.fingerprint or len(validation_dataset) < args.validation_count:
            parser.error("validation must supply distinct held-out records")
        validation_stream = BatchStream(validation_dataset, args.seed + 1)
        for _ in range(args.validation_count):
            tokens, anchor = sample_window(validation_stream, width, torch, has_features=bool(args.shallow_layers))
            probes.append((tokens.tolist(), anchor))
    args.online, args.all_draft_layers = False, not args.shallow_layers
    args.last_layers = layers
    args.checkpoint_dir = str(args.output / "head")
    settings = native_options(args) | speculative_options(args)
    settings["additional_config"]["qwen38_orthrus"]["offline"] = True
    settings["additional_config"]["qwen38_orthrus"]["offline_target_features"] = bool(args.shallow_layers)
    settings["additional_config"]["qwen38_orthrus"]["offline_mix_deep_feature"] = args.mix_deep_feature
    settings["additional_config"]["qwen38_orthrus"]["offline_position_decay"] = args.position_decay
    settings["additional_config"]["qwen38_orthrus"]["offline_teacher_top1_weight"] = args.teacher_top1_weight
    settings["additional_config"]["qwen38_orthrus"]["offline_nemotron_lk"] = args.nemotron_lk
    if args.audit or args.timing:
        settings["worker_extension_cls"] = "qwen38_validation_worker.ValidationWorker"
    llm = LLM(**settings)
    if args.gdn_prefill_backend == "cann":
        llm.collective_rpc("orthrus_use_cann_gdn_prefill")
    records = []
    frozen_before = llm.collective_rpc("orthrus_target_fingerprint") if args.audit else None
    head_before = llm.collective_rpc("orthrus_head_fingerprint") if args.audit else None
    validation_rows, best, head = [], None, None
    last_improvement, stopped_on_plateau = 0, False

    def check(step):
        row = dict(step=step, **validate(llm, probes, args.probe_candidates, width))
        validation_rows.append(row)
        with (args.output / "validation.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(row) + "\n")
        print(json.dumps({"validation": row}), flush=True)
        return row

    if probes:
        initial = check(0)
        best_kl, best_acceptance = initial["kl"], initial["accepted_candidates"]
    with (args.output / "loss.jsonl").open("w") as log:
        for step in range(args.steps):
            tokens, anchor = sample_window(stream, width, torch, has_features=bool(args.shallow_layers))
            start = time.perf_counter()
            method = "orthrus_timed_offline_step" if args.timing else "orthrus_offline_step"
            ranks = llm.collective_rpc(method, args=(tokens.tolist(), anchor, width))
            record = {"step": step + 1, "anchor": anchor, "seconds": time.perf_counter() - start,
                      "sequence_sha256": hashlib.sha256(tokens.numpy().tobytes()).hexdigest(), "ranks": ranks}
            if any(row["layers"] != layers or row["gradient_layers"] != expected_layers for row in ranks):
                raise RuntimeError("offline learner did not select the configured draft layers")
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
            records.append(record)
            if not probes or ((step + 1) % args.validation_every and step + 1 != args.steps):
                continue
            current = check(step + 1)
            if current["kl"] < best_kl * 0.99:
                best_kl, last_improvement = current["kl"], step + 1
            if current["accepted_candidates"] >= best_acceptance + 0.05:
                best_acceptance, last_improvement = current["accepted_candidates"], step + 1
            score = (current["accepted_candidates"], -current["kl"])
            if best is None or score > (best["accepted_candidates"], -best["kl"]):
                previous = head
                head = llm.collective_rpc("orthrus_checkpoint")
                best = current
                (args.output / "best.json").write_text(json.dumps(dict(validation=best, head=head)) + "\n")
                if previous:
                    shutil.rmtree(previous[0]["directory"])
            if step + 1 >= args.min_steps and step + 1 - last_improvement >= args.patience * args.validation_every:
                stopped_on_plateau = True
                break
    if head is None:
        head = llm.collective_rpc("orthrus_checkpoint")
    report = {"mode": "offline_target_feature_suffix" if args.shallow_layers else "offline_all_draft",
              "draft_layers": expected_layers, "data_sha256": dataset.fingerprint, "steps": len(records),
              "eligible_records": len(dataset), "skipped_records": dataset.skipped,
              "seed": args.seed, "loss": ("nemotron_lk" if args.nemotron_lk else
                                         "kl_top1" if args.teacher_top1_weight else "forward_kl"),
              "teacher_top1_weight": args.teacher_top1_weight, "learning_rate": args.learning_rate,
              "mix_deep_feature": args.mix_deep_feature,
              "position_decay": args.position_decay,
              "fit_width": width, "optimizer_device": args.optimizer_device,
              "checkpoint_layers": args.checkpoint_layers, "head": head, "records": records,
              "stats": llm.collective_rpc("orthrus_stats")}
    if probes:
        report.update(validation_sha256=validation_dataset.fingerprint, validation=validation_rows,
                      best_validation=best, stop_reason="plateau" if stopped_on_plateau else "step_budget")
    if args.audit:
        frozen_after = llm.collective_rpc("orthrus_target_fingerprint")
        head_after = llm.collective_rpc("orthrus_head_fingerprint")
        report["audit"] = dict(target_unchanged=frozen_before == frozen_after,
                               draft_changed=head_before != head_after,
                               target_before=frozen_before, target_after=frozen_after,
                               head_before=head_before, head_after=head_after)
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        if frozen_before != frozen_after or head_before == head_after:
            raise AssertionError("offline fitting changed target weights or failed to publish draft updates")
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
