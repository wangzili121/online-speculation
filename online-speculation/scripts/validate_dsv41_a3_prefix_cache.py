#!/usr/bin/env python3
"""Check that rejected cache rows are invisible to the A3 Orthrus draft."""

import argparse
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re
from statistics import median
from time import perf_counter_ns

import torch
from models.deepseek_v4_1_flash_a3.config import BLOCK_SIZE, FLASH, TP_SIZE
from models.deepseek_v4_1_flash_a3.orthrus_draft.attention_history import make_packed_swa_chain, packed_swa_controls
from models.deepseek_v4_1_flash_a3.orthrus_draft.history import packed_history_lookup
from models.deepseek_v4_1_flash_a3.orthrus_draft.packed_indexer import make_packed_draft_indexer, packed_index_controls
from models.deepseek_v4_1_flash_a3.orthrus_draft.sparse_attention import TOPK
from models.deepseek_v4_1_flash_a3.quant import dequantize_mxfp8_cache, quantize_mxfp4_cache, quantize_mxfp8_cache
from pypto.backend import BackendType
from pypto.runtime import ChipWorker, ExecutionMode, RunConfig


def physical_prefix(pages, size):
    logical = torch.arange(size)
    return pages[logical // BLOCK_SIZE].long() * BLOCK_SIZE + logical % BLOCK_SIZE


def change_tail(values, table, visible):
    shape = values.shape
    mask = torch.ones(shape[0] * shape[1], dtype=torch.bool)
    mask[physical_prefix(table, visible)] = False
    changed = values.clone().flatten(0, 1)
    changed[mask] = changed[mask].flip(-1) * -3.0
    return changed.reshape(shape), int(mask.sum())


def validate(args):
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(31127)
    def random(shape, dtype=torch.float32):
        return torch.randn(shape, generator=generator).to(dtype)

    table = torch.tensor([3, 0, 5, 2, 7, 1, 6, 4], dtype=torch.int32)
    pages, rows, head = len(table), args.block, FLASH.head_dim
    capacity = max(16, rows)
    heads = FLASH.num_attention_heads // TP_SIZE
    config = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD,
                       device_id=args.device)
    reports = []

    swa_reference = {}
    cases = []
    if args.swa_baseline:
        module_name = "models.deepseek_v4_1_flash_a3.orthrus_draft._attention_history_benchmark"
        spec = spec_from_file_location(module_name, args.swa_baseline)
        baseline = module_from_spec(spec)
        spec.loader.exec_module(baseline)
        anchors = (0, 19, 128, 257)
    else:
        anchors = (0, 19, 128, 257) if rows == 4 else (257,)

    keys = random((pages, BLOCK_SIZE, 1, head))
    temporary = random((capacity, head), torch.bfloat16)
    temporary[rows:].zero_()
    q = random((rows, heads * head), torch.bfloat16)
    sink = torch.linspace(-4, 4, heads)
    zeros = torch.zeros((BLOCK_SIZE, head), dtype=torch.bfloat16)
    for anchor in anchors:
        altered, dirty = change_tail(keys, table, anchor)
        payloads = [tuple(quantize_mxfp8_cache(x)) for x in (keys, altered)]
        history = dequantize_mxfp8_cache(*payloads[0]).bfloat16().float().reshape(-1, head)
        visible = history[physical_prefix(table, anchor)[-BLOCK_SIZE:]]
        values = torch.cat((visible, temporary[:rows].float())).double()
        scores = q.reshape(rows, heads, head).transpose(0, 1).double() @ values.T * (head ** -0.5)
        scores = torch.cat((scores, sink[:, None, None].expand(-1, rows, 1)), dim=-1)
        swa_reference[anchor] = ((scores.softmax(dim=-1)[..., :-1] @ values).reshape(-1, head).float(),
                                 scores.logsumexp(dim=-1).reshape(-1, 1).float())
        common = (packed_history_lookup("fp8"), *packed_swa_controls(table, anchor, pages),
                  q, temporary, sink, zeros)
        output = (torch.empty((rows * heads, head)), torch.empty((rows * heads, 1)))
        cases.append(("swa", anchor, anchor, dirty, make_packed_swa_chain(pages, heads, rows),
                      [[p.view(torch.uint8), scale, *common] for p, scale in payloads], output))

    index_cases = ((1, 513), (2, 1027))
    if rows == 4:
        index_cases += ((1, 129), (2, 257))
    for ratio, anchor in index_cases:
        index_dim = FLASH.index_head_dim
        index_heads = FLASH.index_n_heads
        half_rope = FLASH.qk_rope_head_dim // 2
        keys = random((pages, BLOCK_SIZE, 1, index_dim))
        visible = anchor // ratio
        altered, dirty = change_tail(keys, table, visible)
        payloads = [quantize_mxfp4_cache(x, 32, "e8m0", round_to_even=True) for x in (keys, altered)]
        bucket, *control = packed_index_controls(table, anchor, ratio, rows)
        common = (
            random((capacity, FLASH.hidden_size), torch.bfloat16),
            random((capacity, FLASH.q_lora_rank), torch.bfloat16),
            random((FLASH.q_lora_rank, index_heads * index_dim), torch.bfloat16) * 0.01,
            random((FLASH.hidden_size, index_heads), torch.bfloat16) * 0.01,
            torch.ones((capacity, half_rope)), torch.zeros((capacity, half_rope)),
        )
        output = (torch.empty((rows, TOPK), dtype=torch.int32),
                  torch.empty((rows,), dtype=torch.int32), torch.empty((rows, TOPK)))
        cases.append((f"index_c{ratio}a", anchor, visible, dirty, make_packed_draft_indexer(pages, bucket, ratio, rows),
                      [[*common, p.view(torch.uint8), scale, *control] for p, scale in payloads], output))

    for name, anchor, visible, dirty, entry, variants, outputs in cases:
        program = entry.compile(*variants[0], *outputs, config=config)
        pair = {}
        if name == "swa" and args.swa_baseline:
            prior = baseline.make_packed_swa_chain(pages, heads, rows).compile(*variants[0], *outputs, config=config)
            pair = {"baseline": prior, "current": program}
        samples = {tag: [] for tag in pair}
        assert any(not torch.equal(a, b) for a, b in zip(*variants, strict=True))
        with ChipWorker(config) as worker:
            device_inputs = [worker.alloc_tensor(x.shape, x.dtype, init=x) for x in variants[0]]
            device_outputs = [worker.alloc_tensor(x.shape, x.dtype) for x in outputs]
            expected = None
            for inputs in variants:
                for current, initial, handle in zip(inputs, variants[0], device_inputs, strict=True):
                    if current is not initial:
                        worker.copy_to(handle.data_ptr, current.data_ptr(), current.nbytes)
                worker.run(program, *device_inputs, *device_outputs, config=config)
                for host, handle in zip(outputs, device_outputs, strict=True):
                    worker.copy_from(host.data_ptr(), handle.data_ptr, host.nbytes)
                if expected is None:
                    expected = tuple(x.clone() for x in outputs)
                else:
                    for got, want in zip(outputs, expected, strict=True):
                        torch.testing.assert_close(got, want, atol=0, rtol=0)
                    if name.startswith("index"):
                        visible_rows = physical_prefix(table, visible)
                        selected, lengths, bias = outputs
                        live = min(visible, TOPK)
                        assert torch.all(lengths == live)
                        assert bool(torch.isin(selected[:, :live], visible_rows).all())
                        if visible <= TOPK:
                            assert torch.equal(selected[:, :live].long(), visible_rows.expand(rows, -1))
                            assert torch.all(selected[:, live:] == -1)
                            assert torch.all(bias[:, :live] == 0) and torch.all(bias[:, live:] == -1e30)
            if pair:
                tags = tuple(pair)
                for step in range(args.warmup + args.rounds):
                    for tag in tags if step % 2 == 0 else tags[::-1]:
                        start = perf_counter_ns()
                        worker.run(pair[tag], *device_inputs, *device_outputs, config=config)
                        duration = (perf_counter_ns() - start) / 1000
                        if step >= args.warmup:
                            samples[tag].append(duration)
                        for host, handle, want in zip(outputs, device_outputs, expected, strict=True):
                            worker.copy_from(host.data_ptr(), handle.data_ptr, host.nbytes)
                            torch.testing.assert_close(host, want, atol=0, rtol=0)
        report = dict(operator=name, anchor=anchor, committed=visible, changed_tail=dirty, exact=True)
        if samples:
            report.update(samples_us=samples, median_us={tag: median(times) for tag, times in samples.items()})
        if name == "swa":
            golden_swa = swa_reference[anchor]
            torch.testing.assert_close(outputs[0], golden_swa[0], atol=1e-5, rtol=1.3e-6)
            torch.testing.assert_close(outputs[1], golden_swa[1], atol=2e-5, rtol=2e-6)
            report.update(output_max_abs=float((outputs[0] - golden_swa[0]).abs().max()),
                          lse_max_abs=float((outputs[1] - golden_swa[1]).abs().max()))
        reports.append(report)
    return dict(passed=True, block=rows, cases=reports)


def add_device_timings(report, log_path, warmup, rounds):
    pattern = re.compile(r"inv=(\d+).*name=chip.run.runner_run.device_wall ts=\d+ dur=(\d+) clk=dev")
    spans = {}
    with log_path.open(errors="replace") as lines:
        for line in lines:
            match = pattern.search(line)
            if match:
                invocation = int(match[1])
                if invocation in spans:
                    raise ValueError(f"Duplicate device span for invocation {invocation}")
                spans[invocation] = int(match[2]) / 1000
    expected = sum(2 + (2 * (warmup + rounds) if "samples_us" in case else 0)
                   for case in report["cases"])
    if set(spans) != set(range(1, expected + 1)):
        raise ValueError("Device trace must contain one window per dispatch")
    invocation = 1
    for case in report["cases"]:
        invocation += 2  # Original and modified future cache.
        if "samples_us" not in case:
            continue
        samples = {"baseline": [], "current": []}
        variants = tuple(samples)
        for step in range(warmup + rounds):
            for tag in variants if step % 2 == 0 else variants[::-1]:
                if step >= warmup:
                    samples[tag].append(spans[invocation])
                invocation += 1
        case.update(device_samples_us=samples,
                    device_median_us={tag: median(times) for tag, times in samples.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--block", type=int, choices=(4, 8, 16, 32), default=16)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--swa-baseline", type=Path, help="Compare a pinned attention_history.py")
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--trace-log", type=Path, help="Read per-dispatch device windows from redirected output")
    args = parser.parse_args()
    if args.rounds < 1 or args.warmup < 0:
        parser.error("Require a positive round count and nonnegative warmup")
    report = validate(args)
    if args.trace_log:
        add_device_timings(report, args.trace_log, args.warmup, args.rounds)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
