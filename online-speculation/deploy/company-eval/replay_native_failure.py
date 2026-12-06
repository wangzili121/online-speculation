"""Replay a saved native greedy request, preserving the original error."""
import argparse
import asyncio
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmark import atomic_json, common_config, digest, install_decode_timers, native_root

INVALID_LOGITS = "Packed greedy producer reported invalid logits"


def failing_wave(report, workload, stage=None):
    failure = report.get("failure", {})
    arm = failure.get("arm")
    request_id, separator, error = failure.get("error", "").partition(": HTTP 500: ")
    if arm not in ("ar", "mtp") or not separator or INVALID_LOGITS not in error:
        raise ValueError("Expected an AR/MTP failure with a packed greedy logits HTTP 500")
    if report["config"]["domain"] != "dspark" or report["config"]["temperature"] != 0:
        raise ValueError("Expected a greedy DeepSpec run")
    waves = workload["stream"]
    longest_index = max(range(len(waves)), key=lambda i: sum(len(row["tokens"]) for row in waves[i]))
    warmup_indices = {0, longest_index}
    token_limit = report["config"]["max_tokens"]
    for index, wave in enumerate(waves):
        if not any(row["id"] == request_id for row in wave):
            continue
        if stage == "warmup" and index not in warmup_indices:
            raise ValueError("Failed request is outside the saved warmup waves")
        if stage is None:
            stage = "warmup" if index in warmup_indices else "stream"
        return arm, index + 1, wave, stage, min(32, token_limit) if stage == "warmup" else token_limit
    raise ValueError("Failed request is absent from the saved stream")


def row_summary(runner, shard, rank, row, width):
    import torch

    logits = torch.empty(width, dtype=torch.bfloat16)
    runner._worker_call(
        "copy_from", logits.data_ptr(), shard.data_ptr, logits.nbytes,
        src_offset=row * logits.nbytes, worker_id=rank,
    )
    finite = logits.isfinite()
    invalid = (~finite).nonzero()
    return dict(
        size=width, finite=int(finite.sum()), nan=int(logits.isnan().sum()),
        posinf=int(logits.isposinf().sum()), neginf=int(logits.isneginf().sum()),
        first_invalid=int(invalid[0, 0]) if invalid.numel() else None,
        max_finite=float(logits[finite].max()) if finite.any() else None,
    )


def capture_failure(runner, packet, valid_rows, vocab, path):
    layout = runner._last_layout
    # A standalone MTP draft validates the teacher-return packet before publishing a layout.
    key = layout["output_key"] if layout else runner._kind_scratch_keys.get("draft")
    record = dict(
        output_key=key, layout=layout, rows=[],
        last_completed_invocation=runner.invocations[-1] if runner.invocations else None,
    )
    for row in valid_rows:
        decisions = packet[:, row, :3].tolist()
        if all(status == 1 for _, _, status in decisions):
            continue
        item = dict(row=row, ranks=[])
        if layout:
            request_index, compact_row = divmod(row, 4)
            counts = layout["counts"]
            count = counts[request_index]
            item["hidden_row"] = sum(counts[:request_index]) + count - min(4, count) + compact_row
        for rank, (token, score, status) in enumerate(decisions):
            entry = dict(rank=rank, token=int(token), score=score, status=int(status))
            try:
                shard = runner.outputs[key][1].shards[rank]
                entry["logits"] = row_summary(runner, shard, rank, row, vocab)
            except Exception as error:
                entry["readback_error"] = repr(error)
            if layout:
                try:
                    from serving.runtime import HIDDEN

                    hidden = runner.outputs[key][0].shards[rank]
                    entry["hidden"] = row_summary(runner, hidden, rank, item["hidden_row"], HIDDEN)
                except Exception as error:
                    entry["hidden_readback_error"] = repr(error)
            item["ranks"].append(entry)
        record["rows"].append(item)
    atomic_json(path, record)


def replay_batches(waves, index, stage, token_limit, from_start):
    if not from_start:
        yield stage, index, waves[index - 1], token_limit
        return
    longest = max(range(len(waves)), key=lambda i: sum(len(row["tokens"]) for row in waves[i]))
    for i in dict.fromkeys((0, longest)):
        yield "warmup", i + 1, waves[i], min(32, token_limit)
    for i, wave in enumerate(waves[:index], 1):
        yield "stream", i, wave, token_limit


async def submit_batches(engine, app, batches, args):
    import httpx

    async def idle():
        deadline = time.monotonic() + 30
        while True:
            counts = engine.scheduler.counts()
            if not (counts["active"] or counts["queued"] or engine.runner.requests):
                return
            if time.monotonic() > deadline:
                raise RuntimeError("Scheduler failed to retire completed requests during replay")
            await asyncio.sleep(.002)

    app.state.engine = engine
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
        for stage, index, wave, token_limit in batches:
            await idle()
            responses = await asyncio.gather(*(client.post("/v1/completions", json=dict(
                model=engine.config.served_model_name, prompt=row["tokens"],
                max_tokens=token_limit, temperature=args.temperature, top_k=args.top_k,
                seed=int.from_bytes(hashlib.sha256(f"{args.seed}:{row['id']}".encode()).digest()[:7], "big"),
            )) for row in wave))
            await idle()
            results = []
            for row, response in zip(wave, responses, strict=True):
                result = dict(id=row["id"], prompt_tokens=len(row["tokens"]), status=response.status_code)
                if response.is_success:
                    result["output_tokens"] = len(response.json()["choices"][0]["token_ids"])
                else:
                    result["error"] = response.text[:600]
                results.append(result)
            if any(result["status"] >= 400 for result in results):
                break
            if stage == "stream" and index % 16 == 0:
                print(f"Replayed {index} stream batches", flush=True)
    return stage, index, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("warmup", "stream"),
                        help="Override stage detection if the failed wave is also used for warmup")
    parser.add_argument("--from-start", action="store_true", help="Replay warmup and all stream batches up to the failure")
    options = parser.parse_args()

    from serving import api, engine, runtime
    from serving.distributed import ServingConfig

    source = Path("/replay")
    output = Path("/output")
    report = json.loads((source / "report.json").read_text())
    workload = json.loads((source / "workload.json").read_text())
    arm, index, wave, stage, token_limit = failing_wave(report, workload, options.stage)
    if options.from_start and stage != "stream":
        parser.error("--from-start requires a stream failure (use --stage stream if needed)")
    args = SimpleNamespace(**report["config"])
    args.model = Path("/model")
    native_pin = os.environ.get("ORTHRUS_EVAL_NATIVE_PIN")
    if (not native_pin or report["source_pins"]["native"] != native_pin
            or not Path(runtime.__file__).resolve().is_relative_to(native_root())):
        raise ValueError("Replay must use the failed run's pinned native serving version")
    devices = os.environ.get("ORTHRUS_EVAL_PHYSICAL_DEVICES")
    if report.get("physical_devices") != devices:
        raise ValueError(f"Replay must use the failed run's NPU_DEVICES={report.get('physical_devices')}")
    for name, expected in report["model_hashes"].items():
        if digest(args.model / name) != expected:
            raise ValueError(f"Replay base model metadata differs: {name}")
    if asyncio.TimeoutError is not TimeoutError:
        api.TimeoutError = asyncio.TimeoutError

    config = ServingConfig(**common_config(args), speculative_tokens=3 if arm == "mtp" else 0)
    instance = engine.InferenceEngine(config)
    diagnostic = output / "diagnostics.json"
    merge = runtime.TensorParallelRunner._merge_packed_decisions

    def inspect_decisions(packet, valid_rows, rows):
        try:
            return merge(packet, valid_rows, rows)
        except ValueError as error:
            if str(error) == INVALID_LOGITS and not diagnostic.exists():
                try:
                    capture_failure(instance.runner, packet, valid_rows, runtime.TP_VOCAB, diagnostic)
                except Exception as capture_error:
                    print(f"Diagnostic capture failed: {capture_error!r}", flush=True)
            raise

    request_ids = ", ".join(row["id"] for row in wave)
    print(f"Replaying {arm} {stage} batch {index} on TP2, cap {token_limit}: {request_ids}", flush=True)
    batches = replay_batches(workload["stream"], index, stage, token_limit, options.from_start)
    with patch.object(runtime.TensorParallelRunner, "_merge_packed_decisions", staticmethod(inspect_decisions)):
        try:
            instance.start()
            install_decode_timers(instance.runner)
            last_stage, last_index, results = asyncio.run(submit_batches(instance, api.app, batches, args))
        finally:
            instance.stop()
    summary = dict(arm=arm, native_pin=native_pin, devices=devices, stage=stage,
                   batch_index=index, max_tokens=token_limit, from_start=options.from_start,
                   last_stage=last_stage, last_batch_index=last_index,
                   original_failure=report["failure"], results=results,
                   captured_logits=diagnostic.exists())
    atomic_json(output / "replay.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return int(any(row["status"] >= 400 for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
