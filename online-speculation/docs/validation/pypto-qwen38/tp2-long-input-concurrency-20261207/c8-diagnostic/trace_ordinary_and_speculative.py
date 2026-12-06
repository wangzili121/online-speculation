"""Benchmark one staged TP2 release against the same greedy request stream."""

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
import hashlib
import json
import os
import struct
from pathlib import Path
import sys
from time import monotonic_ns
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

CONCURRENCIES = (1, 2, 3, 4, 8)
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
    if rolling:
        with ThreadPoolExecutor(max_workers=concurrency) as workers:
            inflight = {workers.submit(collect, submit(i)): i
                        for i in range(min(concurrency, len(prompts)))}
            following = iter(range(len(inflight), len(prompts)))
            while inflight:
                done, _ = wait(inflight, return_when=FIRST_COMPLETED)
                for future in sorted(done, key=inflight.__getitem__):
                    index = inflight.pop(future)
                    save_result(index, future.result())
                    successor = next(following, None)
                    if successor is not None:
                        inflight[workers.submit(collect, submit(successor))] = successor
    else:
        for first in range(0, len(prompts), concurrency):
            batch = [submit(i) for i in range(first, min(len(prompts), first + concurrency))]
            for index, request in enumerate(batch, start=first):
                save_result(index, collect(request))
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
    from serving.orthrus.runner import OrthrusRunner

    runner = engine.runner
    execute = runner._execute
    run_batch = runner._run_batch
    ordinary = super(OrthrusRunner, runner)._run_batch
    canonical = references[1, True]["outputs"]
    batch_ar = references[8, True]["outputs"]
    watched = {tuple(prompts[i + 1]): i for i in (6, 22)}
    trace = []

    def observe(kind, slots, token_ids, positions, previous=None, snapshot_mode=0, fused=False):
        result = execute(kind, slots, token_ids, positions, previous, snapshot_mode, fused)
        if kind != "target":
            return result
        layout = runner._last_layout
        for index, (slot, ids, position) in enumerate(zip(slots, token_ids, positions, strict=True)):
            request = slot.request
            position_in_stream = watched.get(tuple(request.prompt_ids))
            if position_in_stream is None:
                continue
            decisions = []
            stride = layout["logit_stride"]
            count = min(len(ids), stride)
            if slot.phase == "decode":
                prediction_rows = range(count)
            elif slot.completes_prefill:
                prediction_rows = (count - 1,)
            else:
                prediction_rows = ()
            for row in prediction_rows:
                decisions.append(int(runner._compact_greedy(index * stride + row)))
            trace.append(dict(request=position_in_stream, phase=slot.phase,
                              start=position, generated=slot.generated_count, rows=len(ids),
                              decision_tokens=decisions, snapshot_mode=snapshot_mode,
                              batch=[(part.phase, len(x)) for part,x in zip(slots,token_ids,strict=True)]))
        return result

    runner._execute = observe
    try:
        for name, concurrency, implementation in (
            ("ordinary_serial", 1, ordinary),
            ("ordinary_b8_first", 8, ordinary),
            ("speculative_b8", 8, run_batch),
            ("ordinary_b8_repeat", 8, ordinary),
        ):
            runner._run_batch = implementation
            run(engine, [prompts[0]] * concurrency, concurrency, 16)
            trace.clear()
            row = run(engine, prompts[1:], concurrency, OUTPUT, rolling=True)
            row.update(trial=name, first_difference=first_difference(canonical, row["outputs"]),
                       same_band_ar_difference=first_difference(batch_ar, row["outputs"]),
                       observed_requests=list(watched.values()), trace=list(trace))
            report["samples"].append(row)
            save()
            print("C8 target diagnostic", name, row["first_difference"],
                  row["same_band_ar_difference"], flush=True)
    finally:
        runner._run_batch, runner._execute = run_batch, execute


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
        ar = json.loads(Path("ar.json").read_text())
        assert ar["complete"] and all(ar[k] == value for k, value in identity.items())
        references = {(row["concurrency"], row["rolling"]):row for row in ar["samples"]}
    if mode == "orthrus":
        native = json.loads(Path("mtp3.json").read_text())
        assert native["complete"] and all(native[k] == value for k, value in identity.items())
        report.update(cpu_tests=cpu_count, head_manifest_sha256=sha256(config.orthrus_head / "manifest.json"),
                      head_weight_samples=weight_samples(config.orthrus_head),
                      mtp3={(str(row["concurrency"]) + ("-rolling" if row["rolling"] else "")):row["tok_s"]
                            for row in native["samples"]})

    def save():
        write_json(Path("diagnostic.json" if mode == "orthrus" else f"{mode}.json"), report)

    engine.start()
    try:
        if mode == "orthrus":
            compare(engine, prompts, references, report, save)
        else:
            canonical = None
            for rolling in (True,):
                for batch in CONCURRENCIES:
                    run(engine, [prompts[0]] * batch, batch, 16)
                    row = run(engine, prompts[1:], batch, OUTPUT, rolling=rolling)
                    if canonical is None:
                        canonical = row["outputs"] if references is None else references[1, rolling]["outputs"]
                    reference = canonical if references is None else references[batch, rolling]["outputs"]
                    difference = first_difference(canonical, row["outputs"])
                    same_band = first_difference(reference, row["outputs"])
                    exact = difference is None
                    report["samples"].append(dict(exact=exact, first_difference=difference,
                                                  same_band_ar_difference=same_band, **row))
                    save()
                    print(mode, batch, rolling, round(row["tok_s"], 2), exact, flush=True)
    finally:
        engine.stop()
    report["complete"] = True
    save()


if __name__ == "__main__":
    main()
