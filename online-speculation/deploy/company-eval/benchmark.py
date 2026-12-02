"""Pinned native PyPTO benchmark with one TP2 engine for all comparison arms."""
import argparse
import asyncio
from collections import defaultdict, deque
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from prepare_data import DOMAIN_FILES, data_files, digest, tokenize_workload


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/model"))
    parser.add_argument("--head", type=Path, default=Path("/head"))
    parser.add_argument("--data", type=Path, default=Path("/data"))
    parser.add_argument("--output", type=Path, default=Path("/output"))
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--device-probe", action="store_true", help="Run a small PyPTO operation on both cards first")
    parser.add_argument("--domain", choices=("mixed", *DOMAIN_FILES), default="mixed")
    parser.add_argument("--business", type=Path)
    parser.add_argument("--exclude", type=Path)
    parser.add_argument("--stream", type=int, default=128, help="Requests per domain for online adaptation")
    parser.add_argument("--holdout", type=int, default=32, help="Independent requests per domain")
    parser.add_argument("--context", type=int, choices=(512, 1024), default=1024)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=7)
    parser.add_argument("--concurrency", type=int, choices=(1, 2), default=1)
    parser.add_argument("--layers", type=int, choices=(0, 1, 4), default=1, help="0 runs the offline-head comparison only")
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--publish-every", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--temperature", type=float, choices=(0, 1), default=0)
    parser.add_argument("--top-k", type=int, help="Optional production sampling cap. Omit for full vocabulary")
    parser.add_argument("--export-head", action="store_true")
    parser.add_argument("--replay-seen", action="store_true", help="Diagnostic: rerun the online stream frozen")
    args = parser.parse_args()
    if min(args.stream, args.holdout, args.max_tokens) < 1 or args.max_tokens >= args.context:
        parser.error("Require a nonempty stream and holdout and 1 <= max-tokens < context")
    if not 1 <= args.candidates < args.width <= 32 or args.stride < args.concurrency or args.publish_every < 1:
        parser.error("Invalid draft width, candidate count or update cadence")
    if (args.export_head or args.replay_seen) and not args.layers:
        parser.error("Export and frozen replay require online updates")
    if args.domain == "business" and not args.business:
        parser.error("--domain business requires --business")
    if args.top_k is not None and (args.top_k < 1 or not args.temperature):
        parser.error("--top-k requires positive k and temperature=1")
    return args


def init_report(args, tokenizer, head_mode, mask):
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "report.json").exists():
        raise FileExistsError("Choose a new output directory for each run")
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    payload = ["manifest.json", "rank0.safetensors", "rank1.safetensors"]
    report = dict(complete=False, config=config, model_hashes={
        name: digest(args.model / name) for name in ("config.json", "model.safetensors.index.json")},
        head_hashes={name: digest(args.head / name) for name in payload},
        full_head=head_mode, mask_id=mask, dataset_hashes={
            name: digest(args.data / name) for name in data_files(args.domain)},
        offline_training_prompt_exclusion="normalized exact match" if args.exclude else "unverified",
        tp=2, objective="tv" if args.layers else None,
        packages={name: importlib.metadata.version(name) for name in ("pypto", "simpler", "torch", "transformers")},
        image_id=os.environ.get("ORTHRUS_EVAL_IMAGE_ID"),
        source_pins=dict(qwen="a7b1f541470e350cefd18add5676b53761405461",
                         learner="b15ecf4a78f43dc3e0ccca9bfc8ecc73ed408d6d"),
        physical_devices=os.environ.get("ORTHRUS_EVAL_PHYSICAL_DEVICES"), phases={})
    for name in ("business", "exclude"):
        path = getattr(args, name)
        if path is not None:
            report[name + "_sha256"] = digest(path)
    if (args.head / "conversion.json").is_file():
        report["source_checkpoint_sha256"] = json.loads((args.head / "conversion.json").read_text())["checkpoint_sha256"]
    workload = tokenize_workload(args, tokenizer)
    atomic_json(args.output / "workload.json", workload)
    atomic_json(args.output / "report.json", report)
    return report, workload


def metrics(batches):
    from serving.engine import percentile
    seconds = sum(group["elapsed_s"] for group in batches)
    rows = [req for group in batches for req in group["requests"]]
    stats = defaultdict(int)
    for group in batches:
        for name, count in group["delta"].items():
            stats[name] += count
    proposed, accepted = stats["proposed"], stats["accepted"]
    return dict(requests=len(rows), output_tokens=sum(len(req["tokens"]) for req in rows),
                seconds=seconds, output_tok_s=sum(len(req["tokens"]) for req in rows) / seconds,
                ttft_p95_ms=percentile([req["ttft_ms"] for req in rows if req["ttft_ms"] is not None], .95),
                tpot_p95_ms=percentile([req["tpot_ms"] for req in rows if req["tpot_ms"] is not None], .95),
                accepted_per_draft_round=accepted / stats["rounds"] if stats["rounds"] else None,
                candidate_acceptance=accepted / proposed if proposed else None, counters=dict(stats))


async def run(engine, args, report, workload, save):
    import httpx
    from serving.api import app
    from serving.runtime import TensorParallelRunner

    runner = engine.runner
    learner = runner.learner
    spec = runner._run_batch
    ar = TensorParallelRunner._run_batch.__get__(runner)
    active_stride = learner.stride if learner else None
    if learner:
        learner.stride = None
        learner.records = deque()
    app.state.engine = engine

    async def idle():
        deadline = time.monotonic() + 30
        while True:
            counters = engine.scheduler.counts()
            if not (counters["active"] or counters["queued"] or runner.requests):
                return
            if time.monotonic() > deadline:
                raise RuntimeError("Scheduler failed to retire completed requests")
            await asyncio.sleep(.002)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
        async def batch(items, warm=False):
            await idle()
            before = runner.spec_stats.copy()
            started = time.monotonic()
            responses = await asyncio.gather(*(client.post("/v1/completions", json=dict(
                model=engine.config.served_model_name, prompt=row["tokens"],
                max_tokens=8 if warm else args.max_tokens, temperature=args.temperature, top_k=args.top_k,
                seed=int.from_bytes(hashlib.sha256(f"{args.seed}:{row['id']}".encode()).digest()[:7],
                                    "big"))) for row in items))
            await idle()
            elapsed = time.monotonic() - started
            results = []
            for response, row in zip(responses, items, strict=True):
                if response.is_error:
                    raise RuntimeError(f"{row['id']}: HTTP {response.status_code}: {response.text[:600]}")
                answer = response.raise_for_status().json()
                choice = answer["choices"][0]
                results.append(dict(id=row["id"], tokens=choice["token_ids"],
                                    finish_reason=choice["finish_reason"],
                                    ttft_ms=answer["metrics"]["ttft_ms"], tpot_ms=answer["metrics"]["tpot_ms"]))
            return dict(domain=items[0]["domain"], requests=results, elapsed_s=elapsed,
                        delta={key: value - before[key] for key, value in runner.spec_stats.items()})

        def select(arm):
            runner._run_batch = ar if arm == "ar" else spec
            engine.scheduler.speculative_tokens = 0 if arm == "ar" else args.candidates
            if learner:
                learner.stride = active_stride if arm == "online" else None

        async def phase(name, split, arm):
            await idle()
            select(arm)
            batches = []
            groups = defaultdict(list)
            start_version = learner.published_version if learner else 0
            print(f"{name} starting ({len(workload[split])} batches)", flush=True)
            for index, items in enumerate(workload[split], 1):
                group = await batch(items)
                batches.append(group)
                groups[group["domain"]].append(group)
                if index % 16 == 0:
                    print(f"{name} {index}/{len(workload[split])} batches", flush=True)
            result = dict(total=metrics(batches), by_domain={k: metrics(v) for k, v in groups.items()},
                          start_version=start_version, end_version=learner.published_version if learner else 0,
                          batches=batches)
            if arm != "ar" and not args.temperature:
                reference = report["phases"]["ar_" + split]["batches"]
                result["greedy_mismatches"] = [
                    out["id"] for left, right in zip(reference, batches, strict=True)
                    for ref, out in zip(left["requests"], right["requests"], strict=True)
                    if ref["tokens"] != out["tokens"]]
            report["phases"][name] = result
            save()
            print(name, round(result["total"]["output_tok_s"], 3), "tok/s", flush=True)
            if result.get("greedy_mismatches"):
                raise AssertionError(f"{name}: greedy diverged on {result['greedy_mismatches'][:4]}")
            return result

        for arm in ("ar", "fixed"):
            select(arm)
            await batch(workload["stream"][0], warm=True)
        await phase("ar_stream", "stream", "ar")
        await phase("ar_holdout", "holdout", "ar")
        await phase("fixed_stream", "stream", "fixed")
        await phase("fixed_holdout", "holdout", "fixed")
        if learner:
            online = await phase("online_stream", "stream", "online")
            report["updates"] = list(learner.records)
            save()
            if online["end_version"] <= online["start_version"]:
                raise RuntimeError("The online stream did not publish a head. Use a longer stream or lower --publish-every.")
            select("fixed")
            if learner.pending_update is not None or learner.queued_update is not None:
                raise RuntimeError("Final published head was not settled")
            await phase("frozen_holdout", "holdout", "fixed")
            if args.replay_seen:
                await phase("frozen_seen_stream", "stream", "fixed")
            if args.export_head:
                export_head(args.head, args.output / "published-head", args.model, runner, learner)


def export_head(source, destination, model, runner, learner):
    import torch
    from safetensors.torch import load_file, save_file
    from serving.orthrus.checkpoint import FORMAT, load_manifest, rank_weights
    from blockspec.pypto_qwen38.oneserving_tp2_online import SHAPES
    from blockspec.pypto_qwen38.tp2_head_checkpoint import restore_tensor_layout

    if runner.requests or learner.stride is not None or learner.pending_update is not None or destination.exists():
        raise RuntimeError("Export requires idle serving and a fresh output path")
    manifest = json.loads((source / "manifest.json").read_text())
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".orthrus-export-") as directory:
        staging = Path(directory)
        shards = []
        for rank in range(2):
            banks = [None] * learner.first_bank
            for index in range(learner.first_bank, len(SHAPES)):
                shape, dtype = SHAPES[index]
                value = torch.empty(shape, dtype=dtype)
                learner.read(rank, runner.suffix[index], value)
                banks.append(value)
            name = f"rank{rank}.safetensors"
            tensors = load_file(str(source / name), device="cpu")
            save_file(restore_tensor_layout(tensors, banks), str(staging / name))
            del tensors
            for bank, reconstructed in zip(banks, rank_weights(staging / name), strict=True):
                if bank is not None and not torch.equal(bank, reconstructed):
                    raise ValueError("Exported draft tensor fails exact serving bank round-trip")
            shards.append(dict(name=name, sha256=digest(staging / name)))
        if manifest.get("format") != FORMAT:
            manifest["parent_payload_sha256"] = manifest["source_payload_sha256"]
            manifest["source_payload_sha256"] = hashlib.sha256(
                "".join(item["sha256"] for item in shards).encode()).hexdigest()
            manifest["step"] = manifest.get("step", 0) + learner.published_version
            manifest["rank_files"] = shards
        atomic_json(staging / "manifest.json", manifest)
        atomic_json(staging / "benchmark-provenance.json", dict(
            published_version=learner.published_version,
            source_manifest_sha256=digest(source / "manifest.json"), rank_files=shards))
        load_manifest(staging, model)
        staging.chmod(0o755)
        staging.rename(destination)


def add_comparisons(report):
    phases = report["phases"]
    comparisons = {"fixed_stream_vs_ar_stream": ("fixed_stream", "ar_stream")}
    if "online_stream" in phases:
        comparisons.update(online_stream_vs_ar_stream=("online_stream", "ar_stream"),
                           online_stream_vs_fixed_stream=("online_stream", "fixed_stream"),
                           frozen_holdout_vs_fixed_holdout=("frozen_holdout", "fixed_holdout"),
                           frozen_holdout_vs_ar_holdout=("frozen_holdout", "ar_holdout"))
    if "frozen_seen_stream" in phases:
        comparisons["frozen_seen_vs_fixed_stream"] = ("frozen_seen_stream", "fixed_stream")
    report["comparisons_pct"] = {}
    for label, (left, right) in comparisons.items():
        a, b = (phases[name] for name in (left, right))
        series = {domain: (value["output_tok_s"], b["by_domain"][domain]["output_tok_s"])
                  for domain, value in a["by_domain"].items()}
        series["overall"] = (a["total"]["output_tok_s"], b["total"]["output_tok_s"])
        report["comparisons_pct"][label] = {domain: (x / y - 1) * 100 for domain, (x, y) in series.items()}


def main():
    args = arguments()
    from serving.orthrus.checkpoint import load_manifest
    from serving.weight import verify_model_identity
    verify_model_identity(args.model)
    weights = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    missing = sorted({name for name in weights.values() if not (args.model / name).is_file()})
    if missing:
        raise FileNotFoundError(f"Missing base model shards: {missing[:4]}")
    mode, mask = load_manifest(args.head, args.model)
    print("head preflight passed", "full" if mode else "suffix", f"mask={mask}", flush=True)
    if args.preflight:
        import pypto.runtime  # noqa: F401
        import httpx  # noqa: F401
        from serving.api import app  # noqa: F401
        from transformers import AutoTokenizer
        if args.layers:
            from blockspec.pypto_qwen38.oneserving_tp2_online import TP2Online  # noqa: F401
        subprocess.run(["ptoas", "--version"], check=True)
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
        workload = tokenize_workload(args, tokenizer)
        for split, batches in workload.items():
            print(split, sum(map(len, batches)), "eligible requests", flush=True)
        return
    if args.device_probe:
        import sys
        subprocess.run([sys.executable, str(Path(__file__).with_name("device_probe.py")), "0", "1"],
                       check=True, timeout=180)
    from serving.distributed import ServingConfig
    from serving.engine import InferenceEngine

    config = ServingConfig(model_root=args.model, devices=(0, 1), max_model_len=args.context,
                           max_num_batched_tokens=256, max_num_seqs=args.concurrency,
                           speculative_tokens=args.candidates, prefix_cache=False,
                           long_prefill_token_threshold=128, async_scheduling=False,
                           speculative_method="orthrus", orthrus_head=args.head,
                           orthrus_block_size=args.width, orthrus_online_layers=args.layers,
                           orthrus_update_stride=args.stride, orthrus_learning_rate=args.lr,
                           orthrus_publish_every=args.publish_every)
    engine = InferenceEngine(config)
    report, workload = init_report(args, engine.tokenizer, mode, mask)
    save = lambda: atomic_json(args.output / "report.json", report)
    try:
        print("Starting TP2, including model load and PyPTO compilation", flush=True)
        engine.start()
        asyncio.run(run(engine, args, report, workload, save))
        add_comparisons(report)
        report["complete"] = True
    finally:
        try:
            engine.stop()
            report["shutdown"] = True
        finally:
            save()


if __name__ == "__main__":
    main()
