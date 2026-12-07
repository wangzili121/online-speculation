"""End-to-end K16 streaming-score A/B with a common resident model."""

import json
import os
from pathlib import Path
from time import monotonic_ns, sleep

import torch

from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
from serving.orthrus.kernels.draft import make_draft_program
from serving.orthrus.runner import BLOCK, DECAY_BANK, DRAFT_BANKS, HIDDEN, SUFFIX, TP_VOCAB


def main():
    config = ServingConfig.from_env()
    assert config.fixed_k16_solo and config.max_model_len == 2048
    engine = InferenceEngine(config)
    runner = engine.runner
    original_compile = runner.compile_programs
    programs = {}

    def compile_both():
        compiled = original_compile()
        programs["reuse"] = runner.draft_programs[1]

        def meta(shape, dtype):
            return torch.empty((2, *shape), dtype=dtype, device="meta")

        banks = [
            meta(shape, torch.float32 if index == DECAY_BANK else getattr(torch, dtype))
            for index, (_, shape, dtype) in enumerate(DRAFT_BANKS)
        ]
        suffix = [meta(shape, dtype) for shape, dtype in SUFFIX]
        state = [meta(shape, dtype) for shape, dtype in runner.state_specs[:4]]
        ids, row_ids, cos, sin, table, bias, valid, decisions, plan = [
            torch.empty_like(tensor, device="meta") for tensor in runner._draft_inputs(1)
        ]
        baseline = make_draft_program(
            pool_pages=runner.pool_blocks, batch_size=1, gdn_valid_rows=True,
            physical_block_rows=16, context=config.max_model_len, stream_ffn_weights=True, fuse_draft_top1=True,
        )
        programs["reference"] = baseline.compile(
            ids, row_ids, *banks, *suffix, *state, cos, sin, table, bias,
            meta((BLOCK, HIDDEN), torch.bfloat16), meta((16, TP_VOCAB), torch.bfloat16),
            valid, decisions, meta((BLOCK, HIDDEN), torch.bfloat16), -1, plan,
            0, 64, 16, 1, 70, 16, 2, 76, 16, 3, 82, 16,
            0, 1, 0, config=runner.runconfig,
        )
        return [*compiled, programs["reference"]]

    runner.compile_programs = compile_both
    if os.getenv("BENCH_COMPILE_ONLY") == "1":
        print(f"Compiled {len(compile_both())} K16 serving programs", flush=True)
        return

    data = Path(os.environ["BENCH_DATA"]) / "deepspec-gsm8k.jsonl"
    questions = [json.loads(line)["turns"][0] for line in data.read_text().splitlines()[:4]]
    prefix = engine.tokenizer.encode(
        ("Background for a reading-comprehension exercise. " + " ".join(questions) + "\n") * 32,
        add_special_tokens=False,
    )
    requests = []
    for question, length in zip(questions, (1100, 1400, 1650, 1919), strict=True):
        encoded = engine.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False,
        )
        ids = list(encoded if isinstance(encoded, list) else encoded["input_ids"])
        requests.append(prefix[:length - len(ids)] + ids)
    report = {"complete": False, "input_lengths": list(map(len, requests)), "cards": os.environ["BENCH_PHYSICAL_CARDS"],
              "source": os.environ["BENCH_SOURCE"], "context": config.max_model_len, "rows": []}
    path = Path(os.environ["BENCH_OUTPUT"]) / "report.json"

    def save():
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(path)

    released = set()
    original_release = runner.release

    def mark_release(request):
        original_release(request)
        released.add(request.request_id)

    def measure(mode, ids, limit):
        assert not runner.requests and not engine.scheduler.active
        runner.draft_programs[1] = programs[mode]
        before = runner.spec_stats.copy()
        started = monotonic_ns()
        request = engine.submit_tokens(ids, limit, ignore_eos=True)
        while True:
            event, value = request.events.get(timeout=180)
            if event == "done":
                elapsed = monotonic_ns() - started
                break
            if event in ("error", "cancelled"):
                raise RuntimeError((event, value)) from engine.scheduler.error
        while request.request_id not in released:
            if monotonic_ns() - started > elapsed + 5_000_000_000:
                raise RuntimeError("Request was not retired")
            sleep(0.001)
        released.remove(request.request_id)
        stats = {key: value - before[key] for key, value in runner.spec_stats.items()}
        return {"mode": mode, "input_tokens": len(ids), "elapsed_ns": elapsed, "stats": stats,
                "tokens": list(request.generated)}

    save()
    Path(os.environ["ORTHRUS_DEVICE_ADMISSION"]).touch()
    engine.start()
    try:
        runner.release = mark_release
        for mode in ("reference", "reuse"):
            measure(mode, requests[0], 16)
        for index, ids in enumerate(requests):
            modes = ("reference", "reuse") if index % 2 == 0 else ("reuse", "reference")
            pair = [measure(mode, ids, 64) for mode in modes]
            assert pair[0]["tokens"] == pair[1]["tokens"], index
            assert all(pair[0]["stats"][key] == pair[1]["stats"][key]
                       for key in ("rounds", "accepted", "proposed", "verify_calls", "rejected_rounds")), index
            report["rows"].extend(pair)
            print("Matched K16 input", len(ids), flush=True)
            save()
        report["complete"] = True
        save()
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
