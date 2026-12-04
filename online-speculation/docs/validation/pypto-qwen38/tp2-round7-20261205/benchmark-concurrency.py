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
INPUT_LENGTHS = (768, 511, 512, 767, 768, 895, 896, 511, 512, 767, 768, 895, 896)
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
    if expected is None:
        return None
    for request, (left, right) in enumerate(zip(expected, actual, strict=True)):
        for token, (old, new) in enumerate(zip(left, right, strict=True)):
            if old != new:
                return [request, token, old, new]
    return None


def compare(engine, prompts, references, report, save):
    runner = engine.runner
    propose, execute = runner._propose, runner._execute
    seen, accepted = Counter(), Counter()
    draft_batches, verifier_shapes = Counter(), Counter()

    def observe_execute(kind, slots, sequences, positions, *args, **kwargs):
        if kwargs.get("snapshot_mode", 0):
            verifier_shapes[(len(slots), sum(map(len, sequences)))] += 1
        return execute(kind, slots, sequences, positions, *args, **kwargs)

    def observe_proposal(requests, **kwargs):
        draft_batches[len(requests)] += 1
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
    try:
        # Prioritize eight live slots, exactly three, and 1/2/4 requested by the deployment team.
        for batch in (8, 3, 1, 2, 4, 5, 6, 7):
            pattern = "real"
            run(engine, [prompts[0]] * batch, batch, 16)
            reference = references[batch, False]
            expected = reference["outputs"]
            answers = {tuple(prompt): (index, output)
                       for index, (prompt, output) in enumerate(zip(prompts[1:], expected, strict=True))}
            rows = [("real", True), ("near", True)]
            if batch in (3, 8):
                rows += [("near", False)]
            rows += [("low" if batch == 2 else "high", True)]
            for pattern, grouped in rows:
                seen.clear()
                accepted.clear()
                draft_batches.clear()
                verifier_shapes.clear()
                runner._group_four_draft = grouped
                row = run(engine, prompts[1:], batch, OUTPUT)
                difference = first_difference(expected, row["outputs"])
                stats = row["stats"]
                if pattern in PATTERNS and difference is None:
                    assert sum(accepted.values()) == stats["rounds"]
                    assert sum(k * v for k, v in accepted.items()) == stats["accepted"]
                report["samples"].append(dict(pattern=pattern, grouped=grouped, exact=difference is None,
                    first_difference=difference,
                    accepted_per_round=stats["accepted"] / stats["rounds"],
                    draft_batches=dict(draft_batches), verifier_shapes={str(k):v for k,v in verifier_shapes.items()},
                    acceptance_histogram=dict(accepted), **row))
                save()
                print(batch, pattern, grouped, round(stats["accepted"] / stats["rounds"],3),
                      round(row["tok_s"],2), draft_batches, difference, flush=True)
                if difference is not None:
                    break
        pattern = "real"
        runner._group_four_draft = True
        # Mixed-sampling parity tests two independent four-request logits buffers.
        for batch in (3, 7, 8):
            picked = prompts[1:1+batch]
            runner._group_four_draft = True
            candidate = run(engine, picked, batch, 24, mixed=True)
            runner._group_four_draft = False
            reference = run(engine, picked, batch, 24, mixed=True)
            parity = all(candidate[key] == reference[key] for key in ("outputs", "rng_hashes"))
            report.setdefault("mixed_parity", []).append(dict(concurrency=batch, exact=parity))
            save()
        runner._group_four_draft = True
        run_batch = runner._run_batch
        mixed_counts = Counter()

        def observe_mixed(slots, publish_outputs=None):
            prefill = [(i, slot) for i, slot in enumerate(slots) if slot.phase == "prefill"]
            if not prefill or len(prefill) == len(slots):
                return run_batch(slots, publish_outputs=publish_outputs)
            decode = [(i, slot) for i, slot in enumerate(slots) if slot.phase != "prefill"]
            mixed_counts[len(prefill), len(decode)] += 1
            if not split:
                return run_batch(slots, publish_outputs=publish_outputs)
            assert publish_outputs is None
            results = [None] * len(slots)
            for part in (decode, prefill):
                values = run_batch([slot for _, slot in part])
                for (index, _), value in zip(part, values, strict=True):
                    results[index] = value
            return results

        runner._run_batch = observe_mixed
        try:
            for batch in (1, 2, 4, 8):
                for split in ((False,) if batch == 1 else (False, True)):
                    mixed_counts.clear()
                    row = run(engine, prompts[1:], batch, OUTPUT, rolling=True)
                    expected = references[batch, True]["outputs"]
                    exact = row["outputs"] == expected
                    report["samples"].append(dict(pattern="real", exact=exact, split_mixed=split,
                        mixed_batches={str(k):v for k,v in mixed_counts.items()}, **row))
                    save()
                    print(batch, "rolling", split, round(row["tok_s"],2), exact, flush=True)
        finally:
            runner._run_batch = run_batch
        # Keep the physical K8 draft fixed. Exercise the verification budget
        # independently of the scheduler's conservative reservation.
        original_settings = runner.settings
        try:
            if original_settings.speculative_tokens > 5:
                for batch in (1, 4, 8):
                    expected = references[batch, False]["outputs"]
                    answers = {tuple(prompt): (index, output)
                               for index, (prompt, output) in enumerate(zip(prompts[1:], expected, strict=True))}
                    for count in (5, 6):
                        runner.settings = replace(original_settings, speculative_tokens=count)
                        pattern = "near"
                        seen.clear()
                        accepted.clear()
                        draft_batches.clear()
                        verifier_shapes.clear()
                        row = run(engine, prompts[1:], batch, OUTPUT)
                        difference = first_difference(expected, row["outputs"])
                        stats = row["stats"]
                        if difference is None:
                            assert sum(accepted.values()) == stats["rounds"]
                            assert sum(k * v for k, v in accepted.items()) == stats["accepted"]
                        report["samples"].append(dict(pattern="near_budget", candidates=count,
                            exact=difference is None, first_difference=difference,
                            accepted_per_round=stats["accepted"] / stats["rounds"],
                            draft_batches=dict(draft_batches), **row))
                        save()
                        print(batch, "budget", count, round(stats["accepted"] / stats["rounds"],3),
                              round(row["tok_s"],2), flush=True)
        finally:
            runner.settings = original_settings
    finally:
        runner._execute, runner._propose = execute, propose
        runner._group_four_draft = True


def main():
    mode = sys.argv[1]
    here = Path.cwd()
    config = ServingConfig.from_env()
    assert config.max_num_seqs == 8
    cpu_count = None
    if mode == "orthrus":
        tests = unittest.defaultTestLoader.discover(str(here / "pypto-serving-qwen3.8-27B/tests"))
        result = unittest.TextTestRunner().run(tests)
        assert result.wasSuccessful()
        cpu_count = result.testsRun
    engine = InferenceEngine(config)
    dataset = Path("gsm8k-heldout.json")
    questions = json.loads(dataset.read_text())
    assert len(questions) >= 13
    tokenizer = engine.tokenizer
    example_history = "Previous practice questions, for background only.\n" + "\n".join(questions[:13])
    context_tokens = tokenizer.encode(example_history + "\n" + example_history, add_special_tokens=False)
    prompts = []
    for length, question in zip(INPUT_LENGTHS, questions[:13], strict=True):
        width = length - 80
        for attempt in range(8):
            background = tokenizer.decode(context_tokens[:width], skip_special_tokens=True)
            text = f"{background}\n\nNow solve only the following problem.\n{question}"
            result = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=True,
                                                   enable_thinking=False, add_generation_prompt=True)
            prompt = list(result["input_ids"] if hasattr(result, "keys") else result)
            if len(prompt) == length:
                break
            width += length - len(prompt)
        assert len(prompt) == length, (length, len(prompt))
        prompts.append(prompt)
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
    revision_path = Path("optimized-sha" if mode == "orthrus" else "native-sha")
    report = dict(**identity, mode=mode, release=revision_path.read_text().strip(), samples=[])
    references = None
    if mode != "ar":
        ar = json.loads(Path("ar.json").read_text())
        assert ar["complete"] and all(ar[k] == value for k, value in identity.items())
        references = {(row["concurrency"], row["rolling"]):row for row in ar["samples"]}
    if mode == "orthrus":
        native = json.loads(Path("mtp3.json").read_text())
        assert all(native[k] == value for k, value in identity.items())
        report["mtp3_reference_complete"] = native.get("complete", False)
        report.update(cpu_tests=cpu_count, head_manifest_sha256=sha256(config.orthrus_head / "manifest.json"),
                      head_weight_samples=weight_samples(config.orthrus_head),
                      mtp3={(str(row["concurrency"]) + ("-rolling" if row["rolling"] else "")):row["tok_s"]
                            for row in native["samples"]})

    def save():
        write_json(Path(f"{mode}.json"), report)

    existing = Path(f"{mode}.json")
    if mode != "orthrus" and existing.is_file():
        old = json.loads(existing.read_text())
        assert all(old[k] == value for k, value in identity.items())
        report["samples"] = old["samples"]
    complete_shapes = {(row["concurrency"], row["rolling"]) for row in report["samples"]}

    engine.start()
    try:
        if mode == "orthrus":
            compare(engine, prompts, references, report, save)
        else:
            for rolling in (False, True):
                for batch in ((1, 2, 4, 8) if rolling else CONCURRENCIES):
                    if (batch, rolling) in complete_shapes:
                        continue
                    run(engine, [prompts[0]] * batch, batch, 16)
                    row = run(engine, prompts[1:], batch, OUTPUT, rolling=rolling)
                    reference = None if references is None else references[batch, rolling]["outputs"]
                    difference = first_difference(reference, row["outputs"])
                    report["samples"].append(dict(exact=difference is None, first_difference=difference, **row))
                    save()
                    print(mode, batch, rolling, round(row["tok_s"], 2), difference, flush=True)
        if mode == "mtp3":
            # Eight 32-token chunks fit the matched global budget. This
            # avoids method-dependent prefill fragment sizes on refill.
            runtime, scheduler = engine.runner, engine.scheduler
            stable = dict(identity, prefill_cap=32, complete=False, ar=[], mtp3=[])
            original = runtime.settings
            original_budget = scheduler.speculative_tokens
            try:
                runtime.chunk_threshold = scheduler.long_prefill_token_threshold = 32
                for candidate_count, key in ((0, "ar"), (3, "mtp3")):
                    runtime.settings = replace(original, speculative_tokens=candidate_count,
                                               long_prefill_token_threshold=32)
                    scheduler.speculative_tokens = candidate_count
                    for batch, rolling in ((3, False), (6, False), (7, False), (8, False), (8, True)):
                        run(engine, [prompts[0]] * batch, batch, 16)
                        row = run(engine, prompts[1:], batch, OUTPUT, rolling=rolling)
                        if key == "mtp3":
                            baseline = next(p for p in stable["ar"] if (p["concurrency"],p["rolling"]) == (batch,rolling))
                            difference = first_difference(baseline["outputs"], row["outputs"])
                            row.update(exact=difference is None, first_difference=difference)
                        stable[key].append(row)
                        write_json(Path("stable-native.json"), stable)
                        print("stable", key, batch, rolling, round(row["tok_s"],2), row.get("first_difference"), flush=True)
                stable["complete"] = True
                write_json(Path("stable-native.json"), stable)
            finally:
                runtime.settings = original
                runtime.chunk_threshold = original.long_prefill_token_threshold
                scheduler.long_prefill_token_threshold = original.long_prefill_token_threshold
                scheduler.speculative_tokens = original_budget
    finally:
        engine.stop()
    report["complete"] = True
    save()


if __name__ == "__main__":
    main()
