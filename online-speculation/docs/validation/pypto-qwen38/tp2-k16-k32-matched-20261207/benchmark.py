"""Compare K16 and K32 using one worker and a single set of resident weights."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic_ns, sleep

import torch

from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
from serving.orthrus.kernels.draft import make_draft_program
from serving.orthrus.runner import BLOCK, DECAY_BANK, DRAFT_BANKS, HIDDEN, SUFFIX, TP_VOCAB
from serving.runtime import shared


WIDTHS = (16, 32)
DATASETS = ("gsm8k", "humaneval", "mt-bench")
OUTPUT_LIMIT = 128


class DraftArms:
    """Retain one target, verifier, cache, and head across both draft geometries."""

    def __init__(self, config, engine):
        self.runner = engine.runner
        self.scheduler = engine.scheduler
        self.settings = {32: config, 16: replace(config, orthrus_block_size=16, speculative_tokens=15)}
        self.programs = {}
        self.inputs = {}
        self.outputs = {}
        runner = self.runner
        for field in ("valid", "decisions"):
            name = f"orthrus_1_{field}"
            tensor = runner._host_slabs[name]
            self.inputs.setdefault(32, {})[name] = tensor
            self.inputs.setdefault(16, {})[name] = shared((2, 16, *tensor.shape[2:]), tensor.dtype)
            runner._host_slabs[f"bench_k16_{field}"] = self.inputs[16][name]
        self.compile_original = runner.compile_programs
        self.start_original = runner.start
        runner.compile_programs = self.compile
        runner.start = self.start

    def compile(self):
        runner = self.runner
        compiled = self.compile_original()
        self.programs[32] = runner.draft_programs[1]

        def meta(shape, dtype):
            return torch.empty((2, *shape), dtype=dtype, device="meta")

        banks = [meta(shape, torch.float32 if index == DECAY_BANK else getattr(torch, dtype))
                 for index, (_, shape, dtype) in enumerate(DRAFT_BANKS)]
        suffix = [meta(shape, dtype) for shape, dtype in SUFFIX]
        state = [meta(shape, dtype) for shape, dtype in runner.state_specs[:4]]
        inputs = [
            self.inputs[16].get(f"orthrus_1_{field}", tensor)
            for field, tensor in zip(
                ("ids", "rows", "cos", "sin", "table", "bias", "valid", "decisions", "plan"),
                runner._draft_inputs(1), strict=True,
            )
        ]
        ids, row_ids, cos, sin, table, bias, valid, decisions, plan = (
            torch.empty_like(value, device="meta") for value in inputs
        )
        draft = make_draft_program(
            pool_pages=runner.pool_blocks, batch_size=1, gdn_valid_rows=True,
            physical_block_rows=16, context=runner.settings.max_model_len,
            stream_ffn_weights=True, fuse_draft_top1=True,
        )
        self.programs[16] = draft.compile(
            ids, row_ids, *banks, *suffix, *state, cos, sin, table, bias,
            meta((BLOCK, HIDDEN), torch.bfloat16), meta((16, TP_VOCAB), torch.bfloat16),
            valid, decisions, meta((BLOCK, HIDDEN), torch.bfloat16), -1, plan,
            0, 64, 16, 1, 70, 16, 2, 76, 16, 3, 82, 16,
            0, 1, 0, config=runner.runconfig,
        )
        return [*compiled, self.programs[16]]

    def start(self):
        self.start_original()
        runner = self.runner
        self.outputs[32] = runner.draft_output[1]
        hidden, _ = self.outputs[32]
        headroom = min(rank["headroom_bytes"] - rank["orthrus_extra_bytes"] for rank in runner.admission)
        extra_bytes = 16 * TP_VOCAB * torch.bfloat16.itemsize
        if headroom < extra_bytes:
            raise RuntimeError("K16 comparison logits exceed the memory budget")
        runner._orthrus_q16_next_norm = True
        runner._orthrus_q16_fuse_gdn_gate = os.getenv("BENCH_Q16_GDN") == "1"
        self.outputs[16] = hidden, (runner._allocate((16, TP_VOCAB), torch.bfloat16),)

    def select(self, width):
        runner = self.runner
        if runner.requests or self.scheduler.active:
            raise RuntimeError("Switch the draft arm only between requests")
        runner.settings = self.settings[width]
        self.scheduler.speculative_tokens = width - 1
        runner.draft_rows[1] = width
        runner._host_slabs.update(self.inputs[width])
        runner.draft_programs[1] = self.programs[width]
        runner.draft_output[1] = self.outputs[width]


def local_prompts(engine, data, per_dataset):
    prompts = {}
    for dataset in DATASETS:
        path = data / f"deepspec-{dataset}.jsonl"
        entries = []
        for line in path.read_text().splitlines():
            user = json.loads(line)["turns"][0]
            encoded = engine.tokenizer.apply_chat_template(
                [{"role": "user", "content": user}], tokenize=True,
                add_generation_prompt=True, enable_thinking=False,
            )
            ids = list(encoded if isinstance(encoded, list) else encoded["input_ids"])
            if len(ids) + OUTPUT_LIMIT <= engine.config.max_model_len:
                entries.append(ids)
            if len(entries) == per_dataset:
                break
        if len(entries) != per_dataset:
            raise RuntimeError(f"Insufficient matching requests for {dataset}")
        prompts[dataset] = entries
    return prompts


def aggregate(rows):
    stats = Counter()
    accepted = Counter()
    routes = Counter()
    for row in rows:
        stats.update(row["stats"])
        accepted.update({int(k): int(v) for k, v in row["accepted_histogram"].items()})
        routes.update(row["routes"])
    tokens = sum(len(row["tokens"]) for row in rows)
    elapsed = sum(row["elapsed_ns"] for row in rows)
    rounds = stats["rounds"]
    return {
        "tok_s": tokens * 1e9 / elapsed, "tokens": tokens, "rounds": rounds,
        "accepted_per_round": stats["accepted"] / rounds,
        "verify_calls_per_round": stats["verify_calls"] / rounds,
        "draft_ms_per_round": stats["draft_ns"] / rounds / 1e6,
        "verify_ms_per_round": stats["verify_ns"] / rounds / 1e6,
        "accepted_histogram": dict(sorted(accepted.items())), "routes": dict(routes),
        "ttft_ms_median": float(torch.tensor([row["ttft_ms"] for row in rows]).median()),
    }


def main():
    config = ServingConfig.from_env()
    assert config.max_num_seqs == 1 and config.draft_width == 32 and config.speculative_tokens == 31
    assert config.orthrus_verify_rows == 16 and not config.orthrus_online_layers and not config.prefix_cache
    engine = InferenceEngine(config)
    runner = engine.runner
    arms = DraftArms(config, engine)
    if os.getenv("BENCH_COMPILE_ONLY") == "1":
        print(f"Compiled {len(runner.compile_programs())} serving programs", flush=True)
        return

    data = Path(os.environ["BENCH_DATA"])
    path = Path(os.environ["BENCH_OUTPUT"]) / "report.json"
    prompts = local_prompts(engine, data, int(os.getenv("BENCH_PER_DATASET", "4")))
    report = {
        "complete": False, "source": os.environ["BENCH_SOURCE"], "tp": 2, "cards": os.environ["BENCH_PHYSICAL_CARDS"],
        "context": config.max_model_len, "step_budget": config.max_num_batched_tokens,
        "max_output_tokens": OUTPUT_LIMIT, "sampling": "greedy", "verification": "adaptive 8/16",
        "q16_fused_gdn": os.getenv("BENCH_Q16_GDN") == "1",
        "model_index_sha256": sha256((config.model_root / "model.safetensors.index.json").read_bytes()).hexdigest(),
        "head_manifest_sha256": sha256((config.orthrus_head / "manifest.json").read_bytes()).hexdigest(),
        "dataset_sha256": {name: sha256((data / f"deepspec-{name}.jsonl").read_bytes()).hexdigest()
                           for name in DATASETS},
        "input_lengths": {name: list(map(len, values)) for name, values in prompts.items()},
        "real": [], "replay": [],
    }

    def save():
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(path)

    gate = Path(os.environ["ORTHRUS_DEVICE_ADMISSION"])
    execute = runner._execute
    run_batch = runner._run_batch
    propose = runner._propose
    release = runner.release
    released = set()
    route_counts = Counter()
    accepted_histogram = Counter()
    replay = None
    pattern = ()
    replay_round = 0

    def mark_release(request):
        release(request)
        released.add(request.request_id)

    def observe_execute(kind, slots, tokens, positions, *args, **kwargs):
        result = execute(kind, slots, tokens, positions, *args, **kwargs)
        if kind == "target" and kwargs.get("snapshot_mode", 0):
            route_counts[kwargs["snapshot_mode"]] += 1
        return result

    def observe_batch(*args, **kwargs):
        start_rounds = runner.spec_stats["rounds"]
        start_accepted = runner.spec_stats["accepted"]
        result = run_batch(*args, **kwargs)
        rounds = runner.spec_stats["rounds"] - start_rounds
        if rounds:
            assert rounds == 1
            accepted_histogram[runner.spec_stats["accepted"] - start_accepted] += 1
        return result

    def replay_proposals(requests, **kwargs):
        nonlocal replay_round
        original = propose(requests, **kwargs)
        if replay is None:
            return original
        ((slot, count),), ((tokens, law),) = requests, original
        assert law is None and len(tokens) == count
        position = slot.generated_count
        keep = min(count, len(replay) - position, pattern[replay_round % len(pattern)])
        replay_round += 1
        selected = replay[position:position + keep]
        if keep < count and position + keep < len(replay):
            selected.append((replay[position + keep] + 1) % (TP_VOCAB * 2))
        selected.extend(tokens[len(selected):])
        return [(selected, None)]

    def measure(dataset, index, width, limit=OUTPUT_LIMIT):
        nonlocal replay_round
        arms.select(width)
        route_counts.clear()
        accepted_histogram.clear()
        replay_round = 0
        before = runner.spec_stats.copy()
        started = monotonic_ns()
        request = engine.submit_tokens(prompts[dataset][index], limit)
        first_token = None
        while True:
            event, value = request.events.get(timeout=180)
            if event == "token" and first_token is None:
                first_token = monotonic_ns()
            if event in ("error", "cancelled"):
                raise RuntimeError((event, value)) from engine.scheduler.error
            if event == "done":
                elapsed = monotonic_ns() - started
                break
        while request.request_id not in released:
            if monotonic_ns() - started > elapsed + 5_000_000_000:
                raise RuntimeError("Request cache was not retired")
            sleep(0.001)
        assert request.generated and first_token is not None
        released.remove(request.request_id)
        stats = {key: value - before[key] for key, value in runner.spec_stats.items()}
        assert sum(accepted_histogram.values()) == stats["rounds"]
        return {
            "dataset": dataset, "index": index, "block_width": width, "elapsed_ns": elapsed,
            "ttft_ms": (first_token - started) / 1e6, "tokens": list(request.generated),
            "stats": stats, "accepted_histogram": dict(accepted_histogram), "routes": dict(route_counts),
        }

    save()
    # The launcher confirmed and locked the same device pair before this process.
    # Publish the handoff immediately before the model may create device workers.
    gate.touch()
    engine.start()
    try:
        runner._execute = observe_execute
        runner._run_batch = observe_batch
        runner._propose = replay_proposals
        runner.release = mark_release
        for width in WIDTHS:
            measure("gsm8k", 0, width, 32)
        print("Both widths are warm", flush=True)
        for index in range(len(prompts[DATASETS[0]])):
            for position, dataset in enumerate(DATASETS):
                order = WIDTHS if (index + position) % 2 == 0 else WIDTHS[::-1]
                rows = [measure(dataset, index, width) for width in order]
                if rows[0]["tokens"] != rows[1]["tokens"]:
                    report["first_mismatch"] = rows
                    save()
                    raise RuntimeError(f"Greedy sequences differ for {dataset} prompt {index}")
                report["real"].extend(rows)
                save()
                print("Matched", dataset, index, flush=True)
        report["real_summary"] = {
            str(width): aggregate([row for row in report["real"] if row["block_width"] == width])
            for width in WIDTHS
        }
        report["per_dataset"] = {
            dataset: {str(width): aggregate([row for row in report["real"]
                                             if row["dataset"] == dataset and row["block_width"] == width])
                      for width in WIDTHS}
            for dataset in DATASETS
        }
        save()
        for name, plan in (("approx5", (3, 5, 5, 7)), ("approx11", (8, 10, 12, 14))):
            pattern = plan
            for index, dataset in enumerate(DATASETS):
                replay = next(row["tokens"] for row in report["real"]
                              if row["dataset"] == dataset and row["index"] == 0)
                order = WIDTHS if index % 2 == 0 else WIDTHS[::-1]
                rows = [measure(dataset, 0, width) for width in order]
                assert all(row["tokens"] == replay for row in rows)
                assert rows[0]["stats"]["accepted"] == rows[1]["stats"]["accepted"]
                for row in rows:
                    row["mode"] = name
                report["replay"].extend(rows)
                save()
        report["replay_summary"] = {
            mode: {str(width): aggregate([row for row in report["replay"] if
                                          row["mode"] == mode and row["block_width"] == width])
                   for width in WIDTHS}
            for mode in ("approx5", "approx11")
        }
        report["complete"] = True
        save()
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
