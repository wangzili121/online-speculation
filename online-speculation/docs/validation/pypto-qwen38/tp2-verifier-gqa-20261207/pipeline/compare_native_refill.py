"""Benchmark one staged TP2 release against the same greedy request stream."""

from collections import Counter
from dataclasses import replace
import hashlib
import json
import os
import struct
from pathlib import Path
import sys
from time import monotonic_ns
from threading import Lock
from queue import Queue
from statistics import median
import unittest

from serving.distributed import SamplingParams, ServingConfig
from serving.engine import InferenceEngine

OUTPUT = 64
INPUT_LENGTHS = (768, *((511, 768, 895, 512, 896, 767) * 4))
TEMPERATURE = 0
VOCAB = 248320


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weight_samples(directory):
    records = {}
    for rank in range(2):
        path = directory / f"rank{rank}.safetensors"
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            header_size = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(header_size))
            for name, tensor in sorted(header.items()):
                if name == "__metadata__":
                    continue
                start, end = tensor["data_offsets"]
                for offset in sorted({start, max(start, (start + end) // 2 - 2048), max(start, end - 4096)}):
                    stream.seek(8 + header_size + offset)
                    digest.update(stream.read(min(4096, end - offset)))
        records[f"rank{rank}"] = {"bytes": path.stat().st_size, "tensor_samples_sha256": digest.hexdigest()}
    return records


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)

CONCURRENCIES = (1, 2, 3, 4, 5, 6, 7, 8)
PATTERNS = {"low": (3, 4, 4, 4), "near": (4, 5, 5, 5, 5, 5, 5, 5), "high": (6, 7), "edge": (4, 4, 5, 4, 6, 6, 6)}


def run(engine, prompts, concurrency, limit, *, rolling=False, mixed=False):
    runner = engine.runner
    before = runner.spec_stats.copy()
    result = [None] * len(prompts)
    ttft, tpot = [], []
    rng_hashes = [None] * len(prompts) if mixed else None

    def collect(request):
        while True:
            event, message = request.events.get(timeout=120)
            if event == "done":
                break
            if event in ("error", "cancelled"):
                raise RuntimeError((event, message)) from engine.scheduler.error
        assert len(request.generated) == limit
        return request

    def submit(index):
        params = SamplingParams(temperature=1, top_k=8, seed=419 + index) if mixed and index % 2 else SamplingParams()
        return engine.submit_tokens(prompts[index], limit, sampling=params, ignore_eos=True)

    def save_result(index, request):
        result[index] = list(request.generated)
        if mixed and request.sampling.temperature:
            rng_hashes[index] = hashlib.sha256(request.generator.get_state().numpy().tobytes()).hexdigest()
        timestamps = request.token_times_ns
        ttft.append((timestamps[0] - request.submitted_ns) / 1e6)
        tpot.append((timestamps[-1] - timestamps[0]) / max(1, len(timestamps) - 1) / 1e6)

    begin = monotonic_ns()
    assert rolling and not engine.scheduler.async_scheduling
    scheduler = engine.scheduler
    stage_pending = scheduler._stage_pending
    admission = Lock()

    def stage_wave():
        with admission:
            return stage_pending()

    completed_requests = Queue()
    indexes = {}
    next_index = min(concurrency, len(prompts))
    finish_request = scheduler._finish

    def enqueue(index):
        request = submit(index)
        indexes[request] = index

    def finish_and_refill(request, kind, value):
        nonlocal next_index
        finish_request(request, kind, value)
        completed_requests.put((indexes.pop(request), request))
        if kind == "done" and next_index < len(prompts):
            enqueue(next_index)
            next_index += 1

    scheduler._stage_pending = stage_wave
    scheduler._finish = finish_and_refill
    try:
        with admission:
            for index in range(next_index):
                enqueue(index)
        for _ in prompts:
            index, request = completed_requests.get(timeout=120)
            save_result(index, collect(request))
    finally:
        scheduler._finish = finish_request
        scheduler._stage_pending = stage_pending
    elapsed = (monotonic_ns() - begin) * 1e-9
    p95_index = (len(tpot) * 95 + 99) // 100 - 1
    return dict(concurrency=concurrency, rolling=rolling, mixed=mixed, seconds=elapsed,
                tok_s=len(result) * limit / elapsed, outputs=result, rng_hashes=rng_hashes,
                ttft_p50_ms=median(ttft), tpot_p50_ms=median(tpot), tpot_p95_ms=sorted(tpot)[p95_index],
                stats={key: value - before[key] for key, value in runner.spec_stats.items()})


def first_difference(expected, actual):
    for request, (left, right) in enumerate(zip(expected, actual, strict=True)):
        for token, (old, new) in enumerate(zip(left, right, strict=True)):
            if old != new:
                return [request, token, old, new]
    return None


def compare(engine, prompts, references, report, save):
    runner = engine.runner
    execute = runner._execute
    worker = runner._worker_call
    phase_code = "q4_first"
    wide = False
    greedy = False
    routed = Counter()
    trace = []
    request_indexes = {tuple(ids): i for i, ids in enumerate(prompts)}

    def observe_execute(kind, slots, sequences, positions, previous=None, snapshot_mode=0, fused=False):
        nonlocal wide, greedy
        trace.append([kind, snapshot_mode, fused, [
            [request_indexes[tuple(slot.request.prompt_ids)], slot.phase,
             runner.requests[slot.request.request_id]["slot"], position, len(ids),
             list(ids) if slot.phase == "decode" else None]
            for slot, position, ids in zip(slots, positions, sequences, strict=True)]])
        wide = kind == "target" and snapshot_mode == 2
        greedy = all(slot.request.sampling.temperature == 0 for slot in slots)
        try:
            return execute(kind, slots, sequences, positions, previous, snapshot_mode, fused)
        finally:
            wide = False

    def observe_worker(method, *args, **kwargs):
        if method == "run" and args[0] is runner.programs["target"] and wide:
            change = phase_code.startswith("q8_")
            routed[(change, greedy)] += 1
            if change:
                args = (*args[:-2], int(args[-2]) + 32, args[-1])
        return worker(method, *args, **kwargs)

    runner._execute, runner._worker_call = observe_execute, observe_worker
    try:
        for phase_code in ("q4_first", "q4_repeat", "q8_mixed", "q8_repeat"):
            routed.clear()
            trace.clear()
            row = run(engine, prompts[1:13], 4, 32, rolling=True, mixed=True)
            row["trace"] = list(trace)
            row.update(route=phase_code, routes={str(key): count for key,count in routed.items()})
            report["samples"].append(row)
            if len(report["samples"]) > 1:
                first = report["samples"][0]
                row["first_trace_difference"] = next(
                    (i for i, (left, right) in enumerate(zip(first["trace"], row["trace"]))
                     if left != right),
                    min(len(first["trace"]), len(row["trace"])) if len(first["trace"]) != len(row["trace"]) else None,
                )
                row["first_token_difference"]=first_difference(first["outputs"], row["outputs"])
                row["rng_differences"]=[i for i,(left,right) in enumerate(zip(first["rng_hashes"],row["rng_hashes"],strict=True)) if left != right]
            save()
            print("mixed route", phase_code, row["routes"], row.get("first_token_difference"), row.get("rng_differences"), flush=True)
    finally:
        runner._execute, runner._worker_call = execute, worker


def main():
    mode = sys.argv[1]
    here = Path.cwd()
    config = ServingConfig.from_env()
    assert config.max_num_seqs == 8 and config.max_num_batched_tokens == 1024 and config.long_prefill_token_threshold == 256
    cpu_count = None
    if mode == "orthrus":
        tests = unittest.defaultTestLoader.discover(str(here / "pypto-serving-qwen3.8-27B/tests"))
        result = unittest.TextTestRunner().run(tests)
        assert result.wasSuccessful()
        cpu_count = result.testsRun
    engine = InferenceEngine(config)
    dataset = Path("gsm8k-flow.json")
    questions = json.loads(dataset.read_text())
    assert len(questions) == len(INPUT_LENGTHS)
    tokenizer = engine.tokenizer
    background_questions = json.loads(Path("gsm8k-heldout.json").read_text())
    assert not (set(questions) & set(background_questions))
    example_history = "Previous practice questions, for background only.\n" + "\n".join(background_questions[:13])
    context_tokens = tokenizer.encode(example_history + "\n" + example_history, add_special_tokens=False)
    prompts = []
    marker = "QWEN_BENCHMARK_BACKGROUND_SLOT_12"
    for length, question in zip(INPUT_LENGTHS, questions, strict=True):
        text = f"{marker}\n\nNow solve only the following problem.\n{question}"
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                 enable_thinking=False, add_generation_prompt=True)
        prefix, suffix = rendered.split(marker)
        left = tokenizer.encode(prefix, add_special_tokens=False)
        right = tokenizer.encode(suffix, add_special_tokens=False)
        background_length = length - len(left) - len(right)
        assert 0 <= background_length <= len(context_tokens)
        prompts.append(left + context_tokens[:background_length] + right)
    identity = dict(
        native_release=Path("native-sha").read_text().strip(), host=os.environ["BENCHMARK_NODE"],
        cards=os.environ["ASCEND_RT_VISIBLE_DEVICES"], tp=2, max_num_seqs=config.max_num_seqs,
        model_config_sha256=sha256(config.model_root / "config.json"),
        model_index_sha256=sha256(config.model_root / "model.safetensors.index.json"),
        prompt_ids_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        dataset_sha256=sha256(dataset), input_lengths=list(map(len, prompts[1:])), context=config.max_model_len,
        max_num_batched_tokens=config.max_num_batched_tokens, tokens_per_request=OUTPUT,
        temperature=TEMPERATURE, ignore_eos=True, prefill_cap=config.long_prefill_token_threshold,
        async_scheduling=config.async_scheduling,
    )
    original = json.loads(Path("historical.json").read_text())
    source_fields = ("native_release", "tp", "max_num_seqs",
                     "model_config_sha256", "model_index_sha256", "prompt_ids_sha256",
                     "dataset_sha256", "input_lengths", "context", "max_num_batched_tokens",
                     "tokens_per_request", "temperature", "ignore_eos", "prefill_cap", "async_scheduling")
    assert all(identity[key] == original[key] for key in source_fields)
    revision_path = Path("optimized-sha" if mode == "orthrus" else "native-sha")
    report = dict(**identity, mode=mode, release=revision_path.read_text().strip(), samples=[])
    references = None
    if mode != "ar":
        ar = json.loads(Path("canonical-ar.json").read_text())
        assert ar["complete"] and all(ar[k] == identity[k] for k in source_fields)
        references = {(row["concurrency"], row["rolling"]):row for row in ar["samples"]}
    if mode == "orthrus":
        report.update(cpu_tests=cpu_count, head_manifest_sha256=sha256(config.orthrus_head / "manifest.json"),
                      head_weight_samples=weight_samples(config.orthrus_head),
                      reference_cards=ar["cards"], reference_host=ar["host"])

    def save():
        write_json(Path("mixed-refill.json"), report)

    engine.start()
    try:
        if mode == "orthrus":
            compare(engine, prompts, references, report, save)
        else:
            for rolling in (True,):
                for batch in (1,):
                    run(engine, [prompts[0]] * batch, batch, 16)
                    row = run(engine, prompts[1:], batch, OUTPUT, rolling=rolling)
                    exact = references is None or references[batch, rolling]["outputs"] == row["outputs"]
                    assert exact, (mode, batch, "greedy parity")
                    report["samples"].append(dict(exact=exact, **row))
                    save()
                    print(mode, batch, rolling, round(row["tok_s"], 2), exact, flush=True)
    finally:
        engine.stop()
    report["complete"] = True
    save()


if __name__ == "__main__":
    main()
