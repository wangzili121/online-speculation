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
    for request, (left, right) in enumerate(zip(expected, actual, strict=True)):
        for token, (old, new) in enumerate(zip(left, right, strict=True)):
            if old != new:
                return [request, token, old, new]
    return None


def compare(engine, prompts, references, report, save):
    runner = engine.runner
    propose, execute = runner._propose, runner._execute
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
        for batch in (8, 7, 5, 6, 1, 2, 4):
            pattern = "real"
            run(engine, [prompts[0]] * batch, batch, 16)
            reference = references[batch, False]
            expected = reference["outputs"]
            answers = {tuple(prompt): (index, output)
                       for index, (prompt, output) in enumerate(zip(prompts[1:], expected, strict=True))}
            rows = ([(pattern, width, False) for pattern in ("near", "real")
                     for width in (4, 8)] if batch > 4 else [("real", 4, False)])
            if batch in (6, 8):
                rows += [("near", 8, True)]
            for pattern, group_width, wide_projection in rows:
                seen.clear()
                accepted.clear()
                draft_batches.clear()
                verifier_shapes.clear()
                device_stages.clear()
                runner._max_draft_group = group_width
                runner._orthrus_wide_verify_projections = wide_projection
                row = run(engine, prompts[1:], batch, OUTPUT)
                difference = first_difference(expected, row["outputs"])
                stats = row["stats"]
                if pattern in PATTERNS and difference is None:
                    assert sum(accepted.values()) == stats["rounds"]
                    assert sum(k * v for k, v in accepted.items()) == stats["accepted"]
                report["samples"].append(dict(pattern=pattern, draft_group_width=group_width, wide_verify_projections=wide_projection, exact=difference is None,
                    first_difference=difference, target_stage_ns=dict(device_stages),
                    accepted_per_round=stats["accepted"] / stats["rounds"],
                    draft_batches=dict(draft_batches), verifier_shapes={str(k):v for k,v in verifier_shapes.items()},
                    acceptance_histogram=dict(accepted), **row))
                save()
                print(batch, pattern, group_width, wide_projection, round(stats["accepted"] / stats["rounds"],3),
                      round(row["tok_s"],2), draft_batches, difference, flush=True)
        pattern = "real"
        runner._group_four_draft = True
        # Mixed-sampling parity tests two independent four-request logits buffers.
        for batch in (7, 8):
            picked = prompts[1:1+batch]
            runner._max_draft_group = 8
            candidate = run(engine, picked, batch, 24, mixed=True)
            runner._max_draft_group = 4
            reference = run(engine, picked, batch, 24, mixed=True)
            parity = all(candidate[key] == reference[key] for key in ("outputs", "rng_hashes"))
            report.setdefault("mixed_parity", []).append(dict(concurrency=batch, exact=parity))
            save()
        stable_path = Path("../stable-native.json")
        if stable_path.is_file():
            stable = json.loads(stable_path.read_text())
            assert stable["complete"] and stable["cards"] == report["cards"]
            scheduler = engine.scheduler
            original = runner.settings
            try:
                runner.settings = replace(original, long_prefill_token_threshold=32)
                runner.chunk_threshold = scheduler.long_prefill_token_threshold = 32
                for batch, rolling in ((8, False), (3, False), (6, False), (7, False), (8, True)):
                    expected = next(row["outputs"] for row in stable["ar"]
                                    if (row["concurrency"], row["rolling"]) == (batch, rolling))
                    answers = {tuple(prompt): (index, output)
                               for index, (prompt, output) in enumerate(zip(prompts[1:], expected, strict=True))}
                    runner._max_draft_group = 8
                    runner._orthrus_wide_verify_projections = batch > 4
                    for pattern in (("real", "near") if rolling else ("real", "near", "high")):
                        seen.clear()
                        accepted.clear()
                        draft_batches.clear()
                        verifier_shapes.clear()
                        device_stages.clear()
                        row = run(engine, prompts[1:], batch, OUTPUT, rolling=rolling)
                        difference = first_difference(expected, row["outputs"])
                        stats = row["stats"]
                        if pattern in PATTERNS and difference is None:
                            assert sum(accepted.values()) == stats["rounds"]
                            assert sum(k * v for k, v in accepted.items()) == stats["accepted"]
                        mtp = next(r for r in stable["mtp3"] if (r["concurrency"],r["rolling"]) == (batch,rolling))
                        report.setdefault("fixed_prefill", []).append(dict(pattern=pattern,
                            exact=difference is None, first_difference=difference,
                            mtp_exact=mtp["exact"], mtp_tok_s=mtp["tok_s"],
                            accepted_per_round=stats["accepted"] / max(1, stats["rounds"]),
                            target_stage_ns=dict(device_stages), **row))
                        save()
                        print("stable", batch, rolling, pattern, round(row["tok_s"],2), difference, flush=True)
            finally:
                runner.settings = original
                runner.chunk_threshold = scheduler.long_prefill_token_threshold = original.long_prefill_token_threshold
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
    dataset = Path("../gsm8k-heldout.json")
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
        ar = json.loads(Path("../ar.json").read_text())
        assert ar["complete"] and all(ar[k] == value for k, value in identity.items())
        references = {(row["concurrency"], row["rolling"]):row for row in ar["samples"]}
    if mode == "orthrus":
        native = json.loads(Path("../mtp3.json").read_text())
        assert native["complete"] and all(native[k] == value for k, value in identity.items())
        report.update(cpu_tests=cpu_count, head_manifest_sha256=sha256(config.orthrus_head / "manifest.json"),
                      head_weight_samples=weight_samples(config.orthrus_head),
                      mtp3={(str(row["concurrency"]) + ("-rolling" if row["rolling"] else "")):row["tok_s"]
                            for row in native["samples"]})

    def save():
        write_json(Path(f"{mode}.json"), report)

    engine.start()
    try:
        if mode == "orthrus":
            compare(engine, prompts, references, report, save)
            from state_probe import verify_state
            report["rollback_state"] = []
            for wide_projections in (False, True):
                states = verify_state(engine.runner, prompts[0], prompts[1][-9:],
                                      wide_projections=wide_projections)
                report["rollback_state"].append(dict(wide_verify_projections=wide_projections, rows=states))
                save()
                print("Eight-slot rollback", wide_projections,
                      [r["next_logits_exact"] and all(r["state_equal"].values()) for r in states], flush=True)
            suspect = 5
            prompt = prompts[suspect + 1]
            full_ar = references[1, False]["outputs"][suspect]
            report["first_divergence_probe"] = verify_state(
                engine.runner, prompt, full_ar[:9], positions=(len(prompt),) * 3, accepted=(5, 6, 7))
            save()
        else:
            for rolling in (False, True):
                for batch in ((1, 2, 4, 8) if rolling else CONCURRENCIES):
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
