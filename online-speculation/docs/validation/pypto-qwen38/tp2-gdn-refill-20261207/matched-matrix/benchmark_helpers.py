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
WARMUP = os.environ.get("WARM_DRAFTS") == "1"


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
PATTERNS = {"low": (3, 4, 4, 4), "near": (4, 5, 5, 5, 5, 5, 5, 5), "high": (6, 7)}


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
    runner = engine.runner
    propose, execute = runner._propose, runner._execute
    from serving.orthrus.runner import draft_bucket

    chosen = Counter()
    raw_stages = {}
    worker_call = runner._worker_call
    programs = {id(program): int(size) for size, program in runner.draft_programs.items()}

    def timed_worker_call(method, *args, **kwargs):
        size = programs.get(id(args[0])) if method == "run" and args else None
        if size is None:
            return worker_call(method, *args, **kwargs)
        start = monotonic_ns()
        out = worker_call(method, *args, **kwargs)
        raw_stages.setdefault(size, []).append(monotonic_ns() - start)
        return out

    seen, accepted = Counter(), Counter()
    draft_batches, verifier_shapes, device_stages = Counter(), Counter(), Counter()

    def observe_execute(kind, slots, sequences, positions, *args, **kwargs):
        verifying = kwargs.get("snapshot_mode", 0)
        if verifying:
            verifier_shapes[(len(slots), sum(map(len, sequences)))] += 1
        begin = monotonic_ns()
        result = execute(kind, slots, sequences, positions, *args, **kwargs)
        device_stages["verification" if verifying else "prefill_or_ordinary"] += monotonic_ns() - begin
        return result

    def observe_proposal(requests, **kwargs):
        draft_batches[len(requests)] += 1
        chosen[len(requests), draft_bucket(len(requests))] += 1
        values = propose(requests, **kwargs)
        if pattern not in PATTERNS:
            return values
        candidates = []
        for (slot, count), (tokens, law) in zip(requests, values, strict=True):
            assert law is None and len(tokens) == count
            source = answers.get(tuple(slot.request.prompt_ids))
            if source is None:
                candidates.append((tokens, law))
                continue
            index, expected = source
            request = slot.request.request_id
            lengths = PATTERNS[pattern]
            keep = min(count, lengths[(seen[request] + index) % len(lengths)])
            seen[request] += 1
            start = slot.generated_count
            head = expected[start:start + keep]
            assert len(head) == keep
            if keep < count:
                head = [*head, (expected[start + keep] + 1) % VOCAB, *tokens[keep + 1:]]
            accepted[keep] += 1
            candidates.append((head, law))
        return candidates

    runner._execute = observe_execute
    runner._propose = observe_proposal
    runner._worker_call = timed_worker_call
    try:
        checks = ((5, "near"), (7, "real"), (8, "near"), (6, "sampled"))
        for batch, test_pattern in checks:
            rolling = True
            reference = references[batch, rolling]
            expected = reference["outputs"]
            answers = {tuple(prompt): (index, output)
                       for index, (prompt, output) in enumerate(zip(prompts[1:], expected, strict=True))}
            seen.clear()
            accepted.clear()
            draft_batches.clear()
            verifier_shapes.clear()
            device_stages.clear()
            chosen.clear()
            raw_stages.clear()
            pattern = test_pattern
            sampled = pattern == "sampled"
            row = run(engine, prompts[1:9] if sampled else prompts[1:], batch, OUTPUT,
                      rolling=rolling and not sampled, mixed=sampled)
            difference = first_difference(expected, row["outputs"]) if not sampled else None
            if sampled and WARMUP:
                old_process = json.loads(Path("sampled-reference.json").read_text())
                ref = next(item for item in old_process["samples"] if item["pattern"] == "sampled")
                exact_sample = row["outputs"] == ref["outputs"] and row["rng_hashes"] == ref["rng_hashes"]
                assert exact_sample
            else:
                exact_sample = None
            if not sampled:
                assert difference is None, difference
            stats = row["stats"]
            report["samples"].append(dict(pattern=pattern, exact=exact_sample if sampled else difference is None,
                startup_prewarm=WARMUP,
                chosen_draft_sizes={str(shape):count for shape,count in chosen.items()},
                draft_dispatch_ns={str(size): list(times) for size,times in raw_stages.items()},
                first_difference=difference, target_stage_ns=dict(device_stages),
                verifier_shapes={str(k):v for k,v in verifier_shapes.items()},
                accepted_per_round=stats["accepted"] / max(1, stats["rounds"]), **row))
            save()
            print("grouped release", WARMUP, batch, pattern, round(row["tok_s"], 2), difference, flush=True)
    finally:
        runner._worker_call = worker_call
        runner._execute, runner._propose = execute, propose
        runner._group_four_draft = True


def main():
    mode = sys.argv[1]
    here = Path.cwd()
    config = ServingConfig.from_env()
    assert config.max_num_seqs == 8 and config.max_num_batched_tokens == 1024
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
    background_questions = json.loads(Path("../gsm8k-heldout.json").read_text())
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
        native_release=Path("../native-sha").read_text().strip(), host=os.environ["BENCHMARK_NODE"],
        cards=os.environ["ASCEND_RT_VISIBLE_DEVICES"], tp=2, max_num_seqs=config.max_num_seqs,
        model_config_sha256=sha256(config.model_root / "config.json"),
        model_index_sha256=sha256(config.model_root / "model.safetensors.index.json"),
        prompt_ids_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        dataset_sha256=sha256(dataset), input_lengths=list(map(len, prompts[1:])), context=config.max_model_len,
        max_num_batched_tokens=config.max_num_batched_tokens, tokens_per_request=OUTPUT,
        temperature=TEMPERATURE, ignore_eos=True, prefill_cap=config.long_prefill_token_threshold,
        async_scheduling=config.async_scheduling,
    )
    revision_path = Path("optimized-sha" if mode == "orthrus" else "native-sha")
    report = dict(**identity, mode=mode, release=revision_path.read_text().strip(), samples=[])
    references = None
    if mode != "ar":
        for file in ("ar-upper.json", "ar-wide.json", "sampled-reference.json"):
            reference = json.loads(Path(file).read_text())
            assert reference["complete"] and all(reference[k] == value for k, value in identity.items() if k != "cards")
        references = {(row["concurrency"], row["rolling"]):row
                      for file in ("ar-upper.json", "ar-wide.json")
                      for row in json.loads(Path(file).read_text())["samples"]}
    if mode == "orthrus":
        report.update(cpu_tests=cpu_count, head_manifest_sha256=sha256(config.orthrus_head / "manifest.json"),
                      head_weight_samples=weight_samples(config.orthrus_head))
        ref = json.loads(Path("sampled-reference.json").read_text())
        assert ref["head_manifest_sha256"] == report["head_manifest_sha256"]
        assert ref["head_weight_samples"] == report["head_weight_samples"]

    def save():
        write_json(Path(f"{mode}-{'warm' if WARMUP else 'cold'}.json"), report)

    warm = engine.runner._warm_draft_programs
    def timed_warmup():
        begin = monotonic_ns()
        if WARMUP:
            warm()
            assert not engine.runner.requests and not engine.runner.spec_stats["rounds"]
        report["draft_prewarm_ms"] = (monotonic_ns() - begin) / 1e6

    engine.runner._warm_draft_programs = timed_warmup
    begin = monotonic_ns()
    engine.start()
    report["ready_ms"] = (monotonic_ns() - begin) / 1e6
    print("startup ready", WARMUP, report["draft_prewarm_ms"], report["ready_ms"], flush=True)
    try:
        if mode == "orthrus":
            compare(engine, prompts, references, report, save)
        else:
            for rolling in (True,):
                for batch in (4, 8):
                    run(engine, [prompts[0]] * batch, batch, 16)
                    row = run(engine, prompts[1:], batch, OUTPUT, rolling=rolling)
                    exact = references is None or references[batch, rolling]["outputs"] == row["outputs"]
                    if not rolling:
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
