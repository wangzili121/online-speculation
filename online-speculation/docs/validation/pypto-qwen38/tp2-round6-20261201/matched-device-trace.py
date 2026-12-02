"""Capture native AR, MTP and Orthrus device windows outside throughput timing."""

from dataclasses import replace
import json
import os
from pathlib import Path
from shutil import copy2
import sys
from time import monotonic_ns
from unittest.mock import patch

from compare_native import run, sha256, write_json
from pypto.runtime import distributed_runner
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
from summarize_decode_trace import summarize


def single_trace_pass(distributed_config, config, dfx_base, run_pass):
    """Collect graph and timing in one dispatch to preserve target and draft state."""
    call = distributed_runner._make_call_config(distributed_config, config, dfx_base=dfx_base,
                                                co_enable_swimlane_dep_gen=True)
    run_pass(call)


def capture(engine, prompts, batch, phase, root):
    runner = engine.runner
    native_execute, native_call = runner._execute_model, runner._worker_call
    current = None
    captured = {}

    def execute(kind, slots, sequences, positions, previous=None, snapshot_mode=0, fused=False):
        nonlocal current
        if len(slots) == batch and all(slot.phase == "decode" for slot in slots):
            widths = tuple(map(len, sequences))
            if phase == "ar" and kind == "target" and widths == (1,) * batch:
                current = ("ar-target", widths, tuple(positions))
            elif phase == "mtp3" and kind == "target" and fused and widths == (4,) * batch:
                current = ("mtp3-fused-target", widths, tuple(positions))
            elif phase == "orth8" and kind == "target" and snapshot_mode == 2 and widths == (8,) * batch:
                current = ("orth8-target", widths, tuple(positions))
        try:
            return native_execute(kind, slots, sequences, positions, previous, snapshot_mode, fused)
        finally:
            current = None

    def worker_call(method, *args, **kwargs):
        if method != "run":
            return native_call(method, *args, **kwargs)
        program = args[0]
        identity = current
        if phase == "orth8" and program is runner.draft_programs[batch]:
            identity = ("orth8-draft", (runner.settings.draft_width,) * batch, None)
        if identity is None or identity[0] in captured:
            return native_call(method, *args, **kwargs)
        name, widths, positions = identity
        program_root = Path(program.output_dir)
        previous = {p: p.stat().st_mtime_ns for p in program_root.rglob("merged_swimlane*.json")}
        kwargs["config"] = replace(kwargs["config"], enable_chip_swimlane=1)
        start = monotonic_ns()
        output = native_call(method, *args, **kwargs)
        elapsed = monotonic_ns() - start
        paths = [p for p in program_root.rglob("merged_swimlane*.json")
                 if previous.get(p) != p.stat().st_mtime_ns]
        if not paths:
            raise RuntimeError(f"Missing device trace for {name}, B{batch}")
        report = []
        for index, source in enumerate(sorted(paths)):
            destination = root / f"B{batch}-{name}-{index}.json"
            copy2(source, destination)
            report.append(dict(path=destination.name, sha256=sha256(destination),
                               **summarize(json.loads(destination.read_text()))))
        captured[name] = dict(query_rows=widths, decode_positions=positions, instrumented_wall_ns=elapsed,
                              traces=report)
        return output

    # Warm every path before tracing and keep the profiling overhead out of the
    # throughput benchmark. Both B2 slots use the same prefix.
    clean = run(engine, prompts, batch, 24)
    runner._execute_model, runner._worker_call = execute, worker_call
    try:
        with patch.object(distributed_runner, "_run_l3_swimlane_two_pass", single_trace_pass):
            sample = run(engine, prompts, batch, 24)
    finally:
        runner._execute_model, runner._worker_call = native_execute, native_call
    assert sample["outputs"] == clean["outputs"], (phase, batch, "profile changed generated tokens")
    expected = {"ar": {"ar-target"}, "mtp3": {"mtp3-fused-target"}, "orth8": {"orth8-draft", "orth8-target"}}
    if set(captured) != expected[phase]:
        raise AssertionError((phase, batch, sorted(captured)))
    return dict(outputs=sample["outputs"], draft_physical_rows=runner.draft_rows[batch] if phase == "orth8" else None,
                traces=captured)


def main():
    phase = sys.argv[1]
    config = ServingConfig.from_env()
    assert config.max_model_len == 512 and config.max_num_seqs == 2
    engine = InferenceEngine(config)
    dataset = Path("gsm8k-heldout.json")
    prompt = engine.tokenizer.apply_chat_template(
        [{"role": "user", "content": json.loads(dataset.read_text())[1]}], tokenize=True,
        enable_thinking=False, add_generation_prompt=True)
    prompt = list(prompt["input_ids"] if hasattr(prompt, "keys") else prompt)
    report = dict(phase=phase, release=Path("code-sha").read_text().strip(), input_len=len(prompt), tp=2,
                  host=os.environ["BENCHMARK_NODE"], cards=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                  context=config.max_model_len, dataset_sha256=sha256(dataset),
                  trace_protocol="single-dispatch-with-dependency-trace",
                  profile_dispatch_exact=True,
                  model_index_sha256=sha256(config.model_root / "model.safetensors.index.json"),
                  head_manifest_sha256=sha256(config.orthrus_head / "manifest.json") if phase == "orth8" else None,
                  batches={})
    root = Path("device-profiles")
    root.mkdir(exist_ok=True)
    engine.start()
    try:
        for batch in (1, 2):
            result = capture(engine, [prompt] * batch, batch, phase, root)
            if phase != "ar":
                reference = json.loads(Path("ar-trace.json").read_text())
                assert result["outputs"] == reference["batches"][str(batch)]["outputs"]
            report["batches"][batch] = result
            write_json(Path(f"{phase}-trace.json"), report)
    finally:
        engine.stop()
    report["complete"] = True
    write_json(Path(f"{phase}-trace.json"), report)


if __name__ == "__main__":
    main()
