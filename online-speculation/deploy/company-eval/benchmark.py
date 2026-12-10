"""Paired native PyPTO benchmark on a fixed TP2 pair."""
import argparse
import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import wraps
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

from prepare_data import DEEPSPEC_COUNTS, DEEPSPEC_REV, DEEPSPEC_SEED, DOMAIN_FILES, data_files, digest, tokenize_workload


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def stream_size(value):
    return "official" if value == "official" else int(value)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/model"))
    parser.add_argument("--head", type=Path, default=Path("/head"))
    parser.add_argument("--data", type=Path, default=Path("/data"))
    parser.add_argument("--output", type=Path, default=Path("/output"))
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--native-baselines", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mtp", action="store_true", help="Include native greedy MTP3")
    parser.add_argument("--serving-stream", action="store_true",
                        help="Measure loopback SSE with continuous refill and asynchronous native scheduling")
    parser.add_argument("--baseline-report", type=Path, help="Reuse compatible native AR/MTP results")
    parser.add_argument("--ubtree-probe-count", type=int,
                        help="Diagnose K16 first rejections on this many saved requests per probe dataset")
    ubtree_mode = parser.add_mutually_exclusive_group()
    ubtree_mode.add_argument("--ubtree-replay", action="store_true", help="Replay fixed-budget trees against saved AR")
    ubtree_mode.add_argument("--ubtree-live", action="store_true", help="Measure live reuse of a matched branch")
    ubtree_mode.add_argument("--ubtree-parallel", action="store_true", help="Verify two branches in one target call")
    ubtree_inputs = parser.add_mutually_exclusive_group()
    ubtree_inputs.add_argument("--ubtree-selector", type=Path, help="Trained Orthrus transition selector")
    ubtree_inputs.add_argument("--ubtree-training-prompts", type=Path, help="Independent tokenized prompts for sampled teacher traces")
    ubtree_inputs.add_argument("--ubtree-linear-sweep", action="store_true", help="Compare 4/6/8-row caps and one-pass K16 against ordinary K16")
    ubtree_inputs.add_argument("--ubtree-suite", action="store_true", help="Measure both serving paths and DDTree coverage")
    ubtree_inputs.add_argument("--ddtree32", action="store_true", help="Benchmark shared-prefix DDTree32 against one-pass K16")
    parser.add_argument("--ddtree-compare-16", action="store_true",
                        help="Include a 16-node tree using a physical 16-row verifier")
    parser.add_argument("--ddtree-adaptive", action="store_true",
                        help="Measure a conditional single fork with native rank decisions and replay its score gate")
    parser.add_argument("--ddtree-max-gap", type=float, default=0.5,
                        help="Maximum early logit gap for an adaptive fork")
    parser.add_argument("--ddtree-exact", action="store_true",
                        help="Also test exact top-two gating at the first four positions")
    parser.add_argument("--one-pass-k16", action="store_true",
                        help="Use sixteen-row linear verification from the first chunk of each K16 round")
    parser.add_argument("--deepspec-online", action="store_true",
                        help="Measure synchronous last-1 and an independently loaded frozen head")
    parser.add_argument("--arena-cohort", choices=("writing", "mixed"), help="English Arena online training stream")
    parser.add_argument("--update-limit", type=int, help="Cap optimizer steps while retaining the final publication")
    parser.add_argument("--device-probe", action="store_true", help="Run a small PyPTO operation on both cards first")
    parser.add_argument("--domain", choices=("mixed", *DOMAIN_FILES), default="mixed")
    parser.add_argument("--business", type=Path)
    parser.add_argument("--exclude", type=Path)
    parser.add_argument("--stream", type=stream_size, default=128,
                        help="Requests per domain, or 'official' for the pinned DeepSpec sample")
    parser.add_argument("--official-limit", type=int, default=0,
                        help="Subsample each official DeepSpec task to this cap (0 keeps the official sample)")
    parser.add_argument("--deepspec-datasets", nargs="+", choices=tuple(DEEPSPEC_COUNTS),
                        help="Select datasets from the official DeepSpec workload")
    parser.add_argument("--holdout", type=int, default=32, help="Independent requests per domain")
    parser.add_argument("--context", type=int, choices=(512, 1024, 2048, 4096), default=1024)
    parser.add_argument("--max-input-tokens", type=int,
                        help="Keep the same eligible prompt pool when comparing output budgets")
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--prefill-chunk", type=int,
                        help="Per-request prefill cap per step (0 uses the remaining batch budget)")
    parser.add_argument("--batch-token-budget", type=int, default=256,
                        help="Total tokens per scheduler step across all active requests")
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=7)
    parser.add_argument("--concurrency", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--layers", type=int, choices=(0, 1, 4), default=1, help="0 runs the offline-head comparison only")
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--publish-every", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--temperature", type=float, choices=(0, 1), default=0)
    parser.add_argument("--top-k", type=int, help="Optional production sampling cap. Omit for full vocabulary")
    parser.add_argument("--export-head", action="store_true")
    parser.add_argument("--replay-seen", action="store_true", help="Diagnostic: rerun the online stream frozen")
    args = parser.parse_args()
    official = args.stream == "official"
    if args.seed is None:
        args.seed = DEEPSPEC_SEED if official else 20261201
    if official and (args.domain != "dspark" or args.seed != DEEPSPEC_SEED or args.business or args.exclude):
        parser.error("Official sampling requires the DeepSpec workload and its published seed and prompts")
    if args.deepspec_datasets and (not official or len(set(args.deepspec_datasets)) != len(args.deepspec_datasets)):
        parser.error("Select distinct --deepspec-datasets with --stream official")
    if args.official_limit < 0:
        parser.error("--official-limit must be nonnegative")
    if not official:
        args.official_limit = 0
    if ((not official and args.stream < 1) or not 1 <= args.max_tokens < args.context or args.holdout < 0):
        parser.error("Require a nonempty stream, a nonnegative holdout and 1 <= max-tokens < context")
    if args.max_input_tokens is not None and not 1 <= args.max_input_tokens <= args.context - args.max_tokens:
        parser.error("--max-input-tokens must fit in context after reserving max-tokens")
    if args.prefill_chunk is not None and not 0 <= args.prefill_chunk <= args.context:
        parser.error("--prefill-chunk must be between 0 and the context limit")
    if args.batch_token_budget < args.concurrency * (args.candidates + 1):
        parser.error("--batch-token-budget must fit one verification block per request")
    if args.layers and not args.holdout:
        parser.error("Online updates require a holdout")
    if args.domain == "dspark":
        k8 = (args.width, args.candidates) == (8, 7)
        k16 = (args.width, args.candidates, args.concurrency) == (16, 15, 1)
        k32 = args.width == 32 and args.candidates in (7, 15, 31) and args.concurrency == 1
        reusable = args.serving_stream and args.repeats == 1 and args.concurrency == 1
        if ((not args.deepspec_online and (args.holdout or args.layers))
                or args.temperature or (not official and args.stream % args.concurrency)
                or not args.mtp or not (k8 or k16 or k32) or (args.baseline_report and not reusable)):
            parser.error("DeepSpec requires paired greedy AR, MTP3 and fixed Orthrus (K8/7 or single-request K16/K32)")
    if args.serving_stream and (
        args.domain != "dspark" or not os.environ.get("ORTHRUS_EVAL_NATIVE_PIN")
    ):
        parser.error("--serving-stream requires the paired native DeepSpec image")
    if args.domain != "dspark" and (args.repeats != 1 or args.concurrency == 4):
        parser.error("Repeated or four-request comparisons require the DeepSpec workload")
    if not 1 <= args.candidates < args.width <= 32 or args.stride < args.concurrency or args.publish_every < 1:
        parser.error("Invalid draft width, candidate count or update cadence")
    if (args.export_head or args.replay_seen) and not args.layers:
        parser.error("Export and frozen replay require online updates")
    if args.domain == "business" and not args.business:
        parser.error("--domain business requires --business")
    if args.mtp and args.temperature:
        parser.error("Native MTP3 requires greedy decoding (temperature=0)")
    if args.top_k is not None and (args.top_k < 1 or not args.temperature):
        parser.error("--top-k requires positive k and temperature=1")
    if args.ubtree_probe_count is not None and (
        args.ubtree_probe_count < 1 or not args.baseline_report or args.domain != "dspark"
        or not official or (args.context, args.width, args.candidates) != (4096, 16, 15)
    ):
        parser.error("UBTree probing requires an official 4K K16 run with a saved AR/MTP baseline")
    if (args.ubtree_replay or args.ubtree_live or args.ubtree_parallel) and args.ubtree_probe_count is None:
        parser.error("UBTree replay and live measurements require --ubtree-probe-count")
    if (args.ubtree_selector or args.ubtree_training_prompts or args.ubtree_linear_sweep or args.ubtree_suite or args.ddtree32) and not args.ubtree_parallel:
        parser.error("UBTree selector, teacher tracing, linear sweep, suite and DDTree32 require --ubtree-parallel")
    if args.ddtree_compare_16 and not args.ddtree32:
        parser.error("--ddtree-compare-16 requires --ddtree32")
    if args.ddtree_adaptive and (not args.ddtree32 or not 0 <= args.ddtree_max_gap <= 4):
        parser.error("--ddtree-adaptive requires --ddtree32 and a max gap in [0, 4]")
    if args.ddtree_exact and not args.ddtree_adaptive:
        parser.error("--ddtree-exact requires --ddtree-adaptive")
    if args.one_pass_k16 and (
        not args.baseline_report or args.domain != "dspark" or not official
        or args.ubtree_probe_count is not None or (args.context, args.width, args.candidates) != (4096, 16, 15)
    ):
        parser.error("--one-pass-k16 requires the saved official 4K K16 reference")
    if args.deepspec_online and (
        args.domain != "dspark" or not official or not args.serving_stream
        or len(args.deepspec_datasets or ()) != 1 or not args.holdout or not args.export_head
        or args.context not in (1024, 4096)
        or (args.width, args.candidates, args.layers, args.concurrency, args.repeats) != (8, 7, 1, 1, 1)
        or args.baseline_report or args.ubtree_probe_count is not None
    ):
        parser.error("--deepspec-online requires one official dataset, a holdout, last-1, K8, 1K/4K context and head export")
    if args.arena_cohort and (not args.deepspec_online or args.deepspec_datasets != ["arena-hard-v2"]
                             or args.official_limit <= args.holdout or args.update_limit is None):
        parser.error("Arena cohorts require the paired online benchmark and a fixed update budget")
    if args.update_limit is not None and (not args.deepspec_online or args.update_limit < args.publish_every
                                          or args.update_limit % args.publish_every):
        parser.error("The online update limit must be a positive multiple of the publication interval")
    return args


def init_report(args, tokenizer, head_mode, mask):
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "report.json").exists():
        raise FileExistsError("Choose a new output directory for each run")
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
              if key != "native_baselines"}
    payload = ["manifest.json", "rank0.safetensors", "rank1.safetensors"]
    report = dict(complete=False, config=config, model_hashes={
        name: digest(args.model / name) for name in ("config.json", "model.safetensors.index.json")},
        head_hashes={name: digest(args.head / name) for name in payload},
        full_head=head_mode, mask_id=mask, dataset_hashes={
            name: digest(args.data / name) for name in data_files(args.domain)},
        offline_training_prompt_exclusion="normalized exact match" if args.exclude else "unverified",
        tp=2, objective="tv" if args.layers else None,
        packages={name: importlib.metadata.version(name) for name in ("pypto", "simpler", "torch", "transformers")},
        image_id=os.environ.get("ORTHRUS_EVAL_IMAGE_ID"), benchmark_sha256=digest(Path(__file__)),
        source_pins=dict(
            qwen=os.environ.get("ORTHRUS_EVAL_QWEN_PIN", "de3a3358c6781cfeb79b748cfa03cae7188c673c"),
            learner=os.environ.get("ORTHRUS_EVAL_LEARNER_PIN", "51774d35e4b408c50bc54acaf1bc5b1a9983a3d8")),
        physical_devices=os.environ.get("ORTHRUS_EVAL_PHYSICAL_DEVICES"),
        host=os.environ.get("ORTHRUS_EVAL_HOST"), phases={})
    if native_pin := os.environ.get("ORTHRUS_EVAL_NATIVE_PIN"):
        report["source_pins"]["native"] = native_pin
    if args.arena_cohort:
        from prepare_data import ARENA_TAGGED_FILE

        report["dataset_hashes"][ARENA_TAGGED_FILE] = digest(args.data / ARENA_TAGGED_FILE)
    if gdn_prefill_patch := os.environ.get("ORTHRUS_EVAL_GDN_PREFILL_PATCH"):
        report["gdn_prefill_patch"] = gdn_prefill_patch
    if online_context_patch := os.environ.get("ORTHRUS_EVAL_ONLINE_CONTEXT_PATCH"):
        report["online_context_patch"] = online_context_patch
    for name in ("business", "exclude"):
        path = getattr(args, name)
        if path is not None:
            report[name + "_sha256"] = digest(path)
    if args.domain == "dspark":
        report["deepspec_revision"] = DEEPSPEC_REV
        report["repeats"] = [{"phases": {}} for _ in range(args.repeats - 1)]
    if (args.head / "conversion.json").is_file():
        report["source_checkpoint_sha256"] = json.loads((args.head / "conversion.json").read_text())["checkpoint_sha256"]
    workload = tokenize_workload(args, tokenizer)
    if "sampling" in workload:
        report["sampling"] = workload["sampling"]
    atomic_json(args.output / "workload.json", workload)
    atomic_json(args.output / "report.json", report)
    return report, workload


def request_batches(waves, serving_stream):
    if not serving_stream:
        return waves
    cohorts = defaultdict(list)
    for wave in waves:
        cohorts[wave[0]["domain"]].extend(wave)
    return list(cohorts.values())


def reuse_baselines(path, report, workload, names):
    source = json.loads(path.read_text())
    for key in ("tp", "model_hashes", "dataset_hashes", "physical_devices", "packages"):
        if source[key] != report[key]:
            raise ValueError(f"Baseline identity differs: {key}")
    if source.get("gdn_prefill_patch") != report.get("gdn_prefill_patch"):
        raise ValueError("Baseline GDN prefill patch differs")
    if source.get("host") and source["host"] != report["host"]:
        raise ValueError("Baseline was measured on a different host")
    old_pins, new_pins = source["source_pins"], report["source_pins"]
    if old_pins.get("native", old_pins["qwen"]) != new_pins.get("native", new_pins["qwen"]):
        raise ValueError("Baseline native Qwen serving revision differs")
    for key in ("domain", "context", "max_tokens", "concurrency", "temperature", "top_k"):
        if source["config"][key] != report["config"][key]:
            raise ValueError(f"Baseline generation setting differs: {key}")
    if report["config"]["domain"] == "dspark":
        for key in ("serving_stream", "repeats", "prefill_chunk", "batch_token_budget"):
            if source["config"][key] != report["config"][key]:
                raise ValueError(f"Baseline serving setting differs: {key}")
    if json.loads(path.with_name("workload.json").read_text()) != workload:
        raise ValueError("Baseline tokenized requests or order differ")
    serving_stream = report["config"]["serving_stream"]
    phases = {}
    for name in names:
        if source["arm_settings"].get(name) != report["arm_settings"][name]:
            raise ValueError(f"Baseline settings differ: {name}")
        if source["shutdown"].get(name) is not True:
            raise ValueError(f"Baseline did not finish: {name}")
        for split in ("stream", "holdout"):
            if not workload[split]:
                continue
            phase = source["phases"][f"{name}_{split}"]
            observed = [(batch["domain"], [req["id"] for req in batch["requests"]])
                        for batch in phase["batches"]]
            expected = [(batch[0]["domain"], [req["id"] for req in batch])
                        for batch in request_batches(workload[split], serving_stream)]
            if observed != expected or phase["total"]["output_tok_s"] <= 0:
                raise ValueError(f"Baseline observations do not cover the workload: {name}_{split}")
            phases[f"{name}_{split}"] = phase
    if "mtp" in names and not phases["mtp_stream"]["total"]["counters"]["proposed"]:
        raise ValueError("Baseline MTP3 did not propose any candidates")
    report["phases"].update(phases)
    report["shutdown"].update(dict.fromkeys(names, True))
    report["reused_baseline"] = dict(arms=list(names), report_sha256=digest(path),
                                     image_id=source.get("image_id"), host=source.get("host"))


def check_saved_k16_reference(path, report, full_head):
    if not full_head:
        raise ValueError("The saved K16 comparison requires the complete offline head")
    reference = json.loads(path.read_text())
    if not reference["complete"] or reference["config"]["width"] != 16:
        raise ValueError("The saved K16 comparison requires a completed K16 report")
    differences = []
    for field in ("head_hashes", "source_pins"):
        saved, current = reference[field], report[field]
        for key in sorted(saved.keys() | current.keys()):
            if saved.get(key) != current.get(key):
                differences.append(f"{field}.{key} saved={saved.get(key)!r}, current={current.get(key)!r}")
    if differences:
        raise ValueError("Saved K16 reference differs\n" + "\n".join(differences))


def install_decode_timers(runner):
    """Measure decode-active steps and the number of decoding requests in each."""
    step = runner._run_batch
    target = runner._execute_model
    proposal = getattr(runner, "_propose", None)
    stats = runner.spec_stats
    stats.update(decode_rounds=0, decode_request_rounds=0, mixed_decode_steps=0,
                 decode_round_ns=0, decode_target_ns=0, decode_draft_ns=0)
    for size in range(1, 5):
        stats[f"decode_batch_{size}"] = stats[f"draft_batch_{size}"] = 0

    def timed_step(slots, *args, **kwargs):
        decoding = sum(slot.phase == "decode" for slot in slots)
        started = time.monotonic_ns()
        result = step(slots, *args, **kwargs)
        if decoding:
            stats["decode_rounds"] += 1
            stats["decode_request_rounds"] += decoding
            stats["mixed_decode_steps"] += int(decoding != len(slots))
            stats[f"decode_batch_{decoding}"] += 1
            stats["decode_round_ns"] += time.monotonic_ns() - started
        return result

    def timed_target(kind, slots, *args, **kwargs):
        started = time.monotonic_ns()
        result = target(kind, slots, *args, **kwargs)
        if kind == "target" and any(slot.phase == "decode" for slot in slots):
            stats["decode_target_ns"] += time.monotonic_ns() - started
        return result

    def timed_proposal(requests, *args, **kwargs):
        started = time.monotonic_ns()
        result = proposal(requests, *args, **kwargs)
        stats["decode_draft_ns"] += time.monotonic_ns() - started
        stats[f"draft_batch_{len(requests)}"] += 1
        return result

    runner._run_batch = timed_step
    runner._execute_model = timed_target
    if proposal is not None:
        runner._propose = timed_proposal


def install_online_timer(runner):
    """Time the synchronous learner callbacks separately from the decode loop."""
    learner = runner.learner
    if learner.executor is not None or learner.overlap_sampling:
        raise ValueError("The online overhead diagnostic requires synchronous learner callbacks")

    def timed(callback):
        @wraps(callback)
        def call(*args, **kwargs):
            started = time.monotonic_ns()
            result = callback(*args, **kwargs)
            runner.spec_stats["online_callback_ns"] += time.monotonic_ns() - started
            return result
        return call

    runner.spec_stats["online_callback_ns"] = 0
    for name in ("capture_history", "capture_hidden", "capture_logits", "capture_teacher", "finish_batch"):
        setattr(learner, name, timed(getattr(learner, name)))


def p95(values):
    ordered = sorted(value for value in values if value is not None)
    if not ordered:
        return None
    position = .95 * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def metrics(batches):
    seconds = sum(group["elapsed_s"] for group in batches)
    rows = [req for group in batches for req in group["requests"]]
    stats = defaultdict(int)
    for group in batches:
        for name, count in group["delta"].items():
            stats[name] += count
    proposed, accepted = stats["proposed"], stats["accepted"]
    rounds = stats.get("rounds", stats.get("decode_request_rounds", 0) if proposed else 0)
    verify_calls = stats.get("verify_calls")
    return dict(requests=len(rows), output_tokens=sum(len(req["tokens"]) for req in rows),
                seconds=seconds, output_tok_s=sum(len(req["tokens"]) for req in rows) / seconds,
                ttft_p95_ms=p95(req["ttft_ms"] for req in rows),
                tpot_p95_ms=p95(req["tpot_ms"] for req in rows),
                accepted_per_draft_round=accepted / rounds if rounds else None,
                draft_ms_per_draft_round=stats["draft_ns"] / rounds / 1e6 if rounds else None,
                verify_calls_per_draft_round=verify_calls / rounds if verify_calls is not None and rounds else None,
                verify_ms_per_draft_round=stats["verify_ns"] / rounds / 1e6 if verify_calls is not None and rounds else None,
                candidate_acceptance=accepted / proposed if proposed else None, counters=dict(stats))


@asynccontextmanager
async def benchmark_client(app, concurrency, streaming):
    import httpx
    if not streaming:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            yield client
        return

    import uvicorn
    # ASGITransport buffers the response body. Use HTTP to observe SSE as it arrives.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, lifespan="off", access_log=False,
                                               log_level="warning", timeout_graceful_shutdown=5))
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            deadline = time.monotonic() + 15
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("Benchmark HTTP server exited during startup")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Benchmark HTTP server did not start")
                await asyncio.sleep(.01)
            limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", limits=limits,
                                         timeout=120, trust_env=False) as client:
                yield client
        finally:
            server.should_exit = True
            await task


async def stream_request(client, row, payload):
    tokens = []
    first = finished = reason = None
    started = time.monotonic()
    async with client.stream("POST", "/v1/completions", json={**payload, "stream": True}) as response:
        if response.is_error:
            await response.aread()
            raise RuntimeError(f"{row['id']}: HTTP {response.status_code}: {response.text[:600]}")
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            received = time.monotonic()
            if data == "[DONE]":
                finished = received
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(f"{row['id']}: {event['error']}")
            for choice in event.get("choices", ()):
                if chunk := choice.get("token_ids"):
                    if first is None:
                        first = received
                    tokens.extend(chunk)
                reason = choice.get("finish_reason") or reason
    if first is None or finished is None or reason is None:
        raise RuntimeError(f"{row['id']}: incomplete completion stream")
    return dict(id=row["id"], tokens=tokens, finish_reason=reason,
                ttft_ms=(first - started) * 1e3,
                tpot_ms=(finished - first) * 1e3 / (len(tokens) - 1) if len(tokens) > 1 else None)


async def refill(items, concurrency, request):
    pending = iter(enumerate(items))
    results = [None] * len(items)

    async def worker():
        for index, row in pending:
            results[index] = await request(row)

    tasks = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(items)))]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return results


async def run(engine, arm, args, report, workload, save):
    from serving.api import app

    runner = engine.runner
    if args.domain == "dspark":
        install_decode_timers(runner)
    learner = getattr(runner, "learner", None)
    active_stride = learner.stride if learner else None
    if learner:
        learner.stride = None
        learner.records = deque()
        if args.update_limit is not None:
            learner.max_updates = args.update_limit
        if args.deepspec_online:
            install_online_timer(runner)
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

    async with benchmark_client(app, args.concurrency, args.serving_stream) as client:
        def request_body(row, token_limit):
            return dict(model=engine.config.served_model_name, prompt=row["tokens"],
                        max_tokens=token_limit, temperature=args.temperature, top_k=args.top_k,
                        seed=int.from_bytes(hashlib.sha256(f"{args.seed}:{row['id']}".encode()).digest()[:7],
                                            "big"))

        async def batch(items, token_limit):
            await idle()
            before = runner.spec_stats.copy()
            started = time.monotonic()
            if args.serving_stream:
                async def request(row):
                    return await stream_request(client, row, request_body(row, token_limit))
                results = await refill(items, args.concurrency, request)
                elapsed = time.monotonic() - started
                await idle()
                if args.deepspec_online:
                    elapsed = time.monotonic() - started
            else:
                responses = await asyncio.gather(*(client.post("/v1/completions", json=request_body(row, token_limit))
                                                   for row in items))
                await idle()
                elapsed = time.monotonic() - started
                results = []
                for response, row in zip(responses, items, strict=True):
                    if response.is_error:
                        raise RuntimeError(f"{row['id']}: HTTP {response.status_code}: {response.text[:600]}")
                    answer = response.raise_for_status().json()
                    choice = answer["choices"][0]
                    results.append(dict(id=row["id"], tokens=choice["token_ids"],
                                        finish_reason=choice["finish_reason"], ttft_ms=answer["metrics"]["ttft_ms"],
                                        tpot_ms=answer["metrics"]["tpot_ms"]))
            return dict(domain=items[0]["domain"], requests=results, elapsed_s=elapsed,
                        delta={key: value - before[key] for key, value in runner.spec_stats.items()})

        async def phase(name, split, arm, observation=report, repeat=1):
            await idle()
            if learner:
                learner.stride = active_stride if arm == "online" else None
            batches = []
            groups = defaultdict(list)
            start_version = (learner.published_version if learner else
                             report["phases"]["online_stream"]["end_version"] if arm == "frozen" else 0)
            waves = request_batches(workload[split], args.serving_stream)
            unit = "datasets" if args.serving_stream else "batches"
            print(f"{name} round {repeat} starting ({len(waves)} {unit})", flush=True)
            for index, items in enumerate(waves, 1):
                if args.serving_stream:
                    print(f"{name} {items[0]['domain']} ({len(items)} requests)", flush=True)
                group = await batch(items, args.max_tokens)
                batches.append(group)
                groups[group["domain"]].append(group)
                if index % 16 == 0:
                    print(f"{name} {index}/{len(workload[split])} batches", flush=True)
            result = dict(total=metrics(batches), by_domain={k: metrics(v) for k, v in groups.items()},
                          start_version=start_version, end_version=learner.published_version if learner else start_version,
                          batches=batches)
            if arm != "ar" and not args.temperature:
                reference = observation["phases"]["ar_" + split]["batches"]
                result["greedy_mismatches"] = [
                    out["id"] for left, right in zip(reference, batches, strict=True)
                    for ref, out in zip(left["requests"], right["requests"], strict=True)
                    if ref["tokens"] != out["tokens"]]
            observation["phases"][name] = result
            save()
            print(name, round(result["total"]["output_tok_s"], 3), "tok/s", flush=True)
            if result.get("greedy_mismatches"):
                message = f"{name}: greedy diverged on {result['greedy_mismatches'][:4]}"
                if arm != "mtp" and args.domain != "dspark":
                    raise AssertionError(message)
                print(message, flush=True)
            return result

        async def train_stream():
            online = await phase("online_stream", "stream", "online")
            report["updates"] = list(learner.records)
            save()
            if online["end_version"] <= online["start_version"]:
                raise RuntimeError("The online stream did not publish a head. Use a longer stream or lower --publish-every.")
            learner.stride = None
            if learner.pending_update is not None or learner.queued_update is not None:
                raise RuntimeError("Final published head was not settled")

        warmup_split = "holdout" if arm == "frozen" else "stream"
        first = workload[warmup_split][0]
        if args.domain == "dspark":
            longest = max(workload[warmup_split], key=lambda items: sum(len(row["tokens"]) for row in items))
            await batch(first, min(32, args.max_tokens))
            if longest != first:
                await batch(longest, min(32, args.max_tokens))
        else:
            await batch(first, 8)
        if args.deepspec_online and arm == "online":
            if learner is None:
                raise RuntimeError("Online comparison requires an enabled learner")
            await train_stream()
            export_head(args.head, args.output / "published-head", args.model, runner, learner)
            return
        if arm == "frozen":
            await phase("frozen_holdout", "holdout", "frozen")
            if args.replay_seen:
                await phase("frozen_seen_stream", "stream", "frozen")
            return
        for repeat, observation in enumerate([report, *report.get("repeats", [])], 1):
            result = await phase(f"{arm}_stream", "stream", arm, observation, repeat)
            if arm == "mtp" and not result["total"]["counters"]["proposed"]:
                raise RuntimeError("Native MTP3 did not propose any candidates")
            if args.domain == "dspark" and not result["total"]["counters"].get(f"decode_batch_{args.concurrency}"):
                raise RuntimeError(f"{arm} did not execute a decode batch of {args.concurrency} requests")
            if (args.domain == "dspark" and arm == "fixed"
                    and not result["total"]["counters"].get(f"draft_batch_{args.concurrency}")):
                raise RuntimeError(f"Orthrus did not draft for {args.concurrency} requests together")
        if workload["holdout"]:
            await phase(f"{arm}_holdout", "holdout", arm)
        if learner:
            await train_stream()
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
    if "mtp_stream" in phases:
        comparisons["mtp_stream_vs_ar_stream"] = ("mtp_stream", "ar_stream")
        for name in ("fixed_stream", "online_stream", "frozen_seen_stream"):
            if name in phases:
                comparisons[f"{name}_vs_mtp_stream"] = (name, "mtp_stream")
    if "frozen_holdout" in phases and "mtp_holdout" in phases:
        comparisons["frozen_holdout_vs_mtp_holdout"] = ("frozen_holdout", "mtp_holdout")
    if "frozen_seen_stream" in phases:
        comparisons["frozen_seen_vs_ar_stream"] = ("frozen_seen_stream", "ar_stream")
    report["comparisons_pct"] = {}
    for label, (left, right) in comparisons.items():
        a, b = (phases[name] for name in (left, right))
        series = {domain: (value["output_tok_s"], b["by_domain"][domain]["output_tok_s"])
                  for domain, value in a["by_domain"].items()}
        series["overall"] = (a["total"]["output_tok_s"], b["total"]["output_tok_s"])
        report["comparisons_pct"][label] = {domain: (x / y - 1) * 100 for domain, (x, y) in series.items()}


def common_config(args):
    prefill_chunk = args.prefill_chunk
    if prefill_chunk is None:
        prefill_chunk = 64 if args.domain == "dspark" else 128
    return dict(model_root=args.model, devices=(0, 1), max_model_len=args.context,
                max_num_batched_tokens=args.batch_token_budget, max_num_seqs=args.concurrency, prefix_cache=False,
                long_prefill_token_threshold=prefill_chunk, async_scheduling=False)


def run_arm(name, config, args, report, workload, save):
    from serving.engine import InferenceEngine

    engine = InferenceEngine(config)
    try:
        if name == "fixed" and args.one_pass_k16:
            engine.runner._use_sixteen_rows = lambda previous_accepted, offset: True
        print(f"Starting {name} on TP2 (model load and PyPTO compilation)", flush=True)
        engine.start()
        asyncio.run(run(engine, name, args, report, workload, save))
    except Exception as error:
        report["failure"] = dict(arm=name, error_type=type(error).__name__, error=str(error))
        raise
    finally:
        try:
            engine.stop()
            report["shutdown"][name] = True
        finally:
            save()


def native_root():
    return Path(__file__).resolve().parent / "native" / "qwen"


def launch_native():
    # Each checkout provides a package named serving. Import native only in a fresh process.
    py_path = [str(native_root())]
    qwen_root = native_root().parent.parent / "qwen"
    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if entry and Path(entry).resolve() != qwen_root:
            py_path.append(entry)
    subprocess.run([sys.executable, __file__, *sys.argv[1:], "--native-baselines"],
                   env=dict(os.environ, PYTHONPATH=os.pathsep.join(py_path)), check=True)


def run_native(args):
    from serving import api, engine
    from serving.distributed import ServingConfig

    native_pin = os.environ.get("ORTHRUS_EVAL_NATIVE_PIN")
    if not native_pin or not Path(engine.__file__).resolve().is_relative_to(native_root()):
        raise RuntimeError("Native serving did not load from the pinned upstream checkout")
    # Upstream catches built-in TimeoutError in its polling loop. Python 3.10
    # asyncio.wait_for raises a distinct exception for the same polling timeout.
    if asyncio.TimeoutError is not TimeoutError:
        api.TimeoutError = asyncio.TimeoutError
    common = {**common_config(args), "async_scheduling": args.serving_stream}
    arms = {"ar": ServingConfig(**common, speculative_tokens=0)}
    if args.mtp:
        arms["mtp"] = ServingConfig(**common, speculative_tokens=3)
    if args.preflight:
        print(f"Native AR/MTP preflight passed at {native_pin}", flush=True)
        return

    report_path = args.output / "report.json"
    report = json.loads(report_path.read_text())
    if report["source_pins"].get("native") != native_pin or report["complete"] or report["phases"]:
        raise ValueError("Native baselines require a fresh report with the matching upstream pin")
    workload = json.loads((args.output / "workload.json").read_text())
    for name, config in arms.items():
        run_arm(name, config, args, report, workload, lambda: atomic_json(report_path, report))


def main():
    args = arguments()
    if args.native_baselines:
        run_native(args)
        return
    has_native = bool(os.environ.get("ORTHRUS_EVAL_NATIVE_PIN"))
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
        for split in ("stream", "holdout"):
            print(split, sum(map(len, workload[split])), "eligible requests", flush=True)
        if "sampling" in workload:
            for name, counts in workload["sampling"].get("coverage", {}).items():
                print(name, f"{counts['eligible']}/{counts['selected']} selected requests fit "
                      f"({counts['official']} in the official sample)", flush=True)
        if has_native:
            launch_native()
        return
    from serving.distributed import ServingConfig
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    report, workload = init_report(args, tokenizer, mode, mask)
    if args.ubtree_probe_count is not None or args.one_pass_k16:
        check_saved_k16_reference(args.baseline_report, report, mode)
    if args.device_probe:
        subprocess.run([sys.executable, str(Path(__file__).with_name("device_probe.py")), "0", "1"],
                       check=True, timeout=180)
    save = lambda: atomic_json(args.output / "report.json", report)
    common = common_config(args)
    arms = [("ar", ServingConfig(**common, speculative_method="qwen3_5_mtp", speculative_tokens=0))]
    if args.mtp:
        arms.append(("mtp", ServingConfig(**common, speculative_method="qwen3_5_mtp", speculative_tokens=3)))
    wide = os.environ.get("ORTHRUS_EVAL_VERIFIER_ROWS") == "8" and args.candidates >= 4 and not args.temperature
    if args.domain == "dspark" and not wide:
        raise RuntimeError("The DSpark workload requires the eight-row verifier image")
    if args.domain == "dspark":
        report["scheduler"] = {key: common[key] for key in (
            "max_model_len", "max_num_batched_tokens", "max_num_seqs", "prefix_cache",
            "long_prefill_token_threshold", "async_scheduling")}
    verify_rows = 16 if args.domain == "dspark" and args.width == 16 else 8 if wide else 4
    verifier = {"orthrus_verify_rows": verify_rows} if wide else {}
    orth = ServingConfig(
        **common, **verifier, speculative_method="orthrus", speculative_tokens=args.candidates,
        orthrus_head=args.head, orthrus_block_size=args.width, orthrus_online_layers=args.layers,
        orthrus_update_stride=args.stride, orthrus_learning_rate=args.lr,
        orthrus_publish_every=args.publish_every)
    fixed_config = replace(orth, orthrus_online_layers=0) if args.deepspec_online else orth
    arms.append(("fixed", fixed_config))
    report["arm_settings"] = {name: dict(method=config.speculative_method,
                                        candidates=config.speculative_tokens)
                              for name, config in arms}
    report["arm_settings"]["fixed"]["verify_rows"] = verify_rows
    if args.one_pass_k16:
        report["arm_settings"]["fixed"]["verifier_policy"] = "one_pass_k16"
    if args.deepspec_online:
        report["arm_settings"]["online"] = {**report["arm_settings"]["fixed"], "last_layers": args.layers,
                                             "feedback_transport": "rank_local_gather_host_staging"}
        report["arm_settings"]["frozen"] = {**report["arm_settings"]["fixed"], "last_layers": 0}
    if args.serving_stream:
        report["scheduler"].pop("async_scheduling")
        for name, settings in report["arm_settings"].items():
            settings["async_scheduling"] = name in ("ar", "mtp")
    report["shutdown"] = {}
    if args.baseline_report:
        native = [name for name, _ in arms if name != "fixed"]
        reuse_baselines(args.baseline_report, report, workload, native)
        arms = [(name, config) for name, config in arms if name == "fixed"]
        if args.ubtree_probe_count is not None:
            if args.ubtree_parallel:
                from ubtree_parallel import run_parallel

                run_parallel(arms[0][1], args, report, workload)
            elif args.ubtree_live:
                from ubtree_live import run_live

                run_live(arms[0][1], args, report, workload)
            elif args.ubtree_replay:
                from ubtree_replay import run_replay

                run_replay(arms[0][1], args, report, workload)
            else:
                from ubtree_probe import run_probe

                run_probe(arms[0][1], args, report, workload)
            return
        save()
        print("Reusing paired native baselines:", ", ".join(native), flush=True)
    elif has_native:
        save()
        launch_native()
        report = json.loads((args.output / "report.json").read_text())
        arms = [(name, config) for name, config in arms if name == "fixed"]
    for name, config in arms:
        run_arm(name, config, args, report, workload, save)
    if args.deepspec_online:
        run_arm("online", orth, args, report, workload, save)
        run_arm("frozen", replace(fixed_config, orthrus_head=args.output / "published-head"),
                args, report, workload, save)
    add_comparisons(report)
    report["complete"] = True
    save()


if __name__ == "__main__":
    main()
