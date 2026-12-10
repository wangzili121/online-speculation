"""Run a fixed K16 arm on the saved DeepSpec tokenized workload."""

import argparse
import asyncio
from collections import defaultdict
import json
import os
from pathlib import Path
from time import monotonic, monotonic_ns

from overlay import ARMS


def cases_for(reference, workload, datasets, per_dataset):
    truth = {}
    for batch in reference["phases"]["ar_stream"]["batches"]:
        for row in batch["requests"]:
            if row["id"] in truth:
                raise ValueError(f"Duplicate AR request {row['id']}")
            truth[row["id"]] = row["tokens"]
    cases = defaultdict(list)
    for batch in workload["stream"]:
        for row in batch:
            if row["domain"] in datasets:
                cases[row["domain"]].append((row, truth[row["id"]]))
    for name in datasets:
        group = cases[name]
        if not group:
            raise ValueError(f"No saved requests for {name}")
        if per_dataset and per_dataset < len(group):
            # Cover the reference output-length range, including endpoints.
            ranked = sorted(group, key=lambda case: len(case[1]))
            indices = [(len(group) - 1) // 2] if per_dataset == 1 else [
                k * (len(ranked) - 1) // (per_dataset - 1) for k in range(per_dataset)]
            selected = {ranked[i][0]["id"] for i in indices}
            group = [case for case in group if case[0]["id"] in selected]
        yield name, group


async def wait_idle(engine):
    deadline = monotonic() + 30
    while True:
        state = engine.scheduler.counts()
        if not (state["active"] or state["queued"] or engine.runner.requests):
            return
        if monotonic() >= deadline:
            raise TimeoutError("Benchmark request failed to retire")
        await asyncio.sleep(.002)


async def measure(engine, cases, args, report, save):
    from benchmark import benchmark_client, install_decode_timers, stream_request
    from serving.api import app

    app.state.engine = engine
    install_decode_timers(engine.runner)
    stats = engine.runner.spec_stats

    async def request(client, row, cap):
        return await stream_request(client, row, dict(model=engine.config.served_model_name,
                                    prompt=row["tokens"], max_tokens=cap, temperature=0))

    all_cases = [case for _, group in cases for case in group]
    warm = [all_cases[0][0], max(all_cases, key=lambda case: len(case[0]["tokens"]))[0]]
    async with benchmark_client(app, 1, True) as client:
        for row in {row["id"]: row for row in warm}.values():
            await request(client, row, min(32, args.cap))
            await wait_idle(engine)
        for name, group in cases:
            results = report["datasets"][name] = []
            for row, target in group:
                await wait_idle(engine)
                before = stats.copy()
                started = monotonic_ns()
                out = await request(client, row, args.cap)
                wall = monotonic_ns() - started
                await wait_idle(engine)
                delta = {key: value - before[key] for key, value in stats.items()}
                truth = target[:args.cap]
                got = out["tokens"]
                mismatch = next((i for i, (a, b) in enumerate(zip(truth, got)) if a != b), None)
                if mismatch is None and len(got) != len(truth):
                    mismatch = min(len(got), len(truth))
                results.append(dict(id=row["id"], input_tokens=len(row["tokens"]), output_tokens=len(got),
                                    wall_ns=wall, ttft_ms=out["ttft_ms"], tpot_ms=out["tpot_ms"],
                                    finish=out["finish_reason"], ar_first_mismatch=mismatch, stats=delta))
                save()
                print(f"{args.arm} {name} {len(results)}/{len(group)} outputs={len(got)} "
                      f"rounds={delta.get('rounds')} match={mismatch is None}", flush=True)
                if mismatch is not None:
                    raise RuntimeError(f"{row['id']} differed from saved greedy AR at output offset {mismatch}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--datasets", nargs="+", default=["gsm8k", "alpaca", "livecodebench"])
    parser.add_argument("--per-dataset", type=int, default=4, help="0 uses every saved case")
    parser.add_argument("--cap", type=int, help="Omit to use the original output cap")
    parser.add_argument("--one-pass", action="store_true", help="Force one-pass K16 in every arm")
    args = parser.parse_args()
    reference = json.loads(Path("/reference/report.json").read_text())
    cfg = reference["config"]
    if not reference["complete"] or not reference.get("full_head") or reference.get("tp") != 2:
        raise ValueError("Expected a completed full-head TP2 report")
    if (cfg["width"], cfg["candidates"], cfg["concurrency"], cfg["layers"], cfg["temperature"]) != (16, 15, 1, 0, 0):
        raise ValueError("Expected frozen greedy K16 with 15 candidates and concurrency 1")
    args.cap = cfg["max_tokens"] if args.cap is None else args.cap
    if not 1 <= args.cap <= cfg["max_tokens"] or args.per_dataset < 0:
        raise ValueError("Invalid cap or sample size")
    if len(set(args.datasets)) != len(args.datasets):
        raise ValueError("Select distinct datasets")

    from benchmark import atomic_json
    from prepare_data import digest
    from serving.distributed import ServingConfig
    from serving.engine import InferenceEngine

    for filename, expected in reference["model_hashes"].items():
        if digest(Path("/model") / filename) != expected:
            raise ValueError(f"Model does not match saved reference: {filename}")
    source = json.loads(Path("/overlay/overlay.json").read_text())
    if source["arm"] != args.arm:
        raise ValueError("The loaded overlay does not match the requested arm")
    settings = reference["arm_settings"]["fixed"]
    one_pass = args.one_pass or settings.get("verifier_policy") == "one_pass_k16" or cfg.get("one_pass_k16", False)
    cases = list(cases_for(reference, json.loads(Path("/reference/workload.json").read_text()),
                           args.datasets, args.per_dataset))
    scheduler = reference.get("scheduler", {})
    config = ServingConfig(model_root=Path("/model"), devices=(0, 1), max_model_len=cfg["context"],
                           max_num_batched_tokens=cfg["batch_token_budget"], max_num_seqs=1,
                           long_prefill_token_threshold=scheduler.get("long_prefill_token_threshold",
                                                                       cfg.get("prefill_chunk") or 0),
                           prefix_cache=scheduler.get("prefix_cache", False),
                           async_scheduling=settings.get("async_scheduling", False),
                           speculative_method="orthrus", speculative_tokens=15,
                           orthrus_head=Path("/head"), orthrus_block_size=16, orthrus_online_layers=0,
                           orthrus_verify_rows=settings["verify_rows"])
    if one_pass and config.orthrus_verify_rows != 16:
        raise ValueError("One-pass requires the 16-row verifier")
    source_pins = {
        name: os.environ[f"ORTHRUS_EVAL_{name.upper()}_PIN"]
        for name in ("qwen", "native", "learner")
        if os.environ.get(f"ORTHRUS_EVAL_{name.upper()}_PIN")
    }
    report = dict(complete=False, overlay=source, source_pins=source_pins,
                  reference_source_pins=reference["source_pins"],
                  image_id=os.environ["EXPERIMENT_IMAGE"], physical_devices=os.environ["EXPERIMENT_DEVICES"],
                  host=os.environ["EXPERIMENT_HOST"], head_hashes=reference["head_hashes"], cap=args.cap,
                  context=cfg["context"], verify_rows=settings["verify_rows"], one_pass=one_pass,
                  reference_report_sha256=digest(Path("/reference/report.json")),
                  workload_sha256=digest(Path("/reference/workload.json")), datasets={})
    path = Path("/output/arm.json")

    def save():
        atomic_json(path, report)

    save()
    engine = InferenceEngine(config)
    try:
        if one_pass:
            engine.runner._use_sixteen_rows = lambda previous_accepted, offset: True
        print(f"Loading and compiling {args.arm} for TP2 K16", flush=True)
        engine.start()
        asyncio.run(measure(engine, cases, args, report, save))
    finally:
        engine.stop()
    report["complete"] = True
    save()


if __name__ == "__main__":
    main()
