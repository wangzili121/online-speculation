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
        runner._max_draft_group = 8
        for batch, rolling, test_pattern in ((8, False, "near"), (6, False, "near"),
                                        (4, False, "near"), (8, False, "real"),
                                        (8, False, "high"), (8, True, "real")):
            reference = references[batch, rolling]
            expected = reference["outputs"]
            answers = {tuple(prompt): (index, output)
                       for index, (prompt, output) in enumerate(zip(prompts[1:], expected, strict=True))}
            modes = ("generic", "wide_projection", "native_grouped", "native_grouped_full_aiv")
            if batch == 4:
                modes = ("generic", "native_grouped")
            if batch == 8 and test_pattern in ("near", "real"):
                modes += ("prefill_bands", "all_fast")
            for mode in modes:
                runner._orthrus_wide_verify_projections = mode not in ("generic", "prefill_bands")
                runner._orthrus_grouped_target_tp = mode.startswith("native_grouped") or mode == "all_fast"
                runner._orthrus_wide_gdn_aiv = mode.endswith("full_aiv") or mode == "all_fast"
                runner._orthrus_native_prefill_bands = mode in ("prefill_bands", "all_fast")
                pattern = "real"
                run(engine, [prompts[0]] * batch, batch, 16)
                pattern = test_pattern
                seen.clear()
                accepted.clear()
                draft_batches.clear()
                verifier_shapes.clear()
                device_stages.clear()
                row = run(engine, prompts[1:], batch, OUTPUT, rolling=rolling)
                diff = first_difference(expected, row["outputs"])
                stats = row["stats"]
                report["samples"].append(dict(pattern=pattern, draft_group_width=8,
                    target_tp=mode, exact=diff is None, first_difference=diff,
                    accepted_per_round=stats["accepted"] / max(1, stats["rounds"]),
                    target_stage_ns=dict(device_stages), draft_batches=dict(draft_batches),
                    verifier_shapes={str(key): count for key, count in verifier_shapes.items()}, **row))
                save()
                print("target_tp", batch, rolling, pattern, mode, round(row["tok_s"],2), diff, flush=True)
    finally:
        runner._orthrus_native_prefill_bands = False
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

    engine.runner._batch_paged_attention = os.environ.get("ORTHRUS_BATCH_PAGED_ATTENTION") == "1"
    report["batch_paged_attention"] = engine.runner._batch_paged_attention
    engine.start()
    try:
        if mode == "orthrus":
            compare(engine, prompts, references, report, save)
            from state_probe import verify_state
            report["rollback_state"] = []
            for grouped, full_aiv in ((False, False), (True, False), (True, True)):
                engine.runner._orthrus_grouped_target_tp = grouped
                engine.runner._orthrus_wide_gdn_aiv = full_aiv
                states = verify_state(engine.runner, prompts[0], prompts[1][-9:], wide_projections=True)
                report["rollback_state"].append(dict(grouped_target_tp=grouped, full_aiv=full_aiv, rows=states))
                save()
                print("Grouped verifier rollback", grouped,
                      [r["next_logits_exact"] and all(r["state_equal"].values()) for r in states], flush=True)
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
