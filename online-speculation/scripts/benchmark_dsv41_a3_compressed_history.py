#!/usr/bin/env python3
"""Pair native FP4 history gather and sparse Draft Attention on the same cache."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter_ns

import pypto.language as pl
import torch
from models.deepseek_v4_1_flash_a3.orthrus_draft.attention_history import make_packed_selection_gather
from models.deepseek_v4_1_flash_a3.orthrus_draft.history import PAGE_ROWS, ROW_TILE, packed_history_lookup
from models.deepseek_v4_1_flash_a3.orthrus_draft.sparse_attention import HEAD_TILE, TILE, TOPK, make_sparse_attention
from models.deepseek_v4_1_flash_a3.orthrus_draft.swa import HEAD_DIM
from models.deepseek_v4_1_flash_a3.quant import dequantize_mxfp4_cache, quantize_mxfp4_cache
from pypto.backend import BackendType
from pypto.runtime import ChipWorker, ExecutionMode, RunConfig


def make_attention(block, pages, baseline=None, *, ordered_prefix=False, shared_prefix=False,
                   sparse_factory=make_sparse_attention, device_lengths=False, head_major_swa=False):
    if baseline is None:
        gather = make_packed_selection_gather(pages, block, ordered_prefix=ordered_prefix, shared_prefix=shared_prefix)
    else:
        entry = pl.jit.inline(auto_scope=False)(
            baseline("fp4", pages, block * TOPK, queries=block)._func,
        )

        @pl.jit.inline(auto_scope=False)
        def gather(codes: pl.Tensor, scales: pl.Tensor, lookup: pl.Tensor,
                   ids: pl.Tensor, lengths: pl.Tensor, bank: pl.Tensor):
            plan = pl.reshape(ids, [block * TOPK // ROW_TILE, ROW_TILE])
            return entry(codes, scales, plan, lengths, lookup, bank)

    sparse = pl.jit.inline(auto_scope=False)(
        sparse_factory(block_size=block, gathered_selection=True, shared_prefix=shared_prefix,
                       head_major_swa=head_major_swa)._func,
    )
    qrows = block * HEAD_TILE
    bank_rows = TOPK if shared_prefix else block * TOPK

    @pl.jit
    def forward(
        codes: pl.Tensor[[pages, PAGE_ROWS, 1, HEAD_DIM // 2], pl.UINT8],
        scales: pl.Tensor[[pages, PAGE_ROWS, 1, HEAD_DIM // 16], pl.BF16],
        lookup: pl.Tensor[[1, 256], pl.INT32],
        ids: pl.Tensor[[block, TOPK], pl.INT32], lengths: pl.Tensor[[block], pl.INT32],
        bias: pl.Tensor[[block, TOPK], pl.FP32], q: pl.Tensor[[qrows, HEAD_DIM], pl.BF16],
        zeros: pl.Tensor[[TILE, HEAD_DIM], pl.BF16],
        local_context: pl.Tensor[[qrows, HEAD_DIM], pl.FP32], local_lse: pl.Tensor[[qrows, 1], pl.FP32],
        bank: pl.InOut[pl.Tensor[[bank_rows, HEAD_DIM], pl.BF16]],
        output: pl.Out[pl.Tensor[[qrows, HEAD_DIM], pl.FP32]],
        lse: pl.Out[pl.Tensor[[qrows, 1], pl.FP32]],
    ):
        if device_lengths:
            selected = pl.create_tensor([block], dtype=pl.INT32)
            for _ in pl.spmd(1, name_hint="orthrus_benchmark_index_lengths"):
                for row in pl.range(block):
                    pl.write(selected, [row], pl.read(lengths, [row]))
        else:
            selected = lengths
        bank = gather(codes, scales, lookup, ids, selected, bank)
        return sparse(q, bank, ids, selected, bias, zeros, local_context, local_lse, output, lse)

    return forward


def trace_device(cases, path, warmup, rounds, *, prior_invocations=0):
    pattern = re.compile(r"inv=(\d+).*name=chip.run.runner_run.device_wall ts=\d+ dur=(\d+) clk=dev")
    spans = {}
    with path.open(errors="replace") as lines:
        for line in lines:
            if match := pattern.search(line):
                assert int(match[1]) not in spans
                spans[int(match[1])] = int(match[2]) / 1000
    steps = warmup + rounds
    assert set(spans) == set(range(1, prior_invocations + len(cases) * steps * 2 + 1))
    for index, case in enumerate(cases):
        samples = {name: [] for name in case.get("samples_us", case.get("samples_ms", {}))}
        order = tuple(samples)
        for step in range(warmup, steps):
            first = prior_invocations + (index * steps + step) * 2 + 1
            for offset, name in enumerate(order if step % 2 == 0 else order[::-1]):
                samples[name].append(spans[first + offset])
        case.update(device_samples_us=samples, device_median_us={name: median(v) for name, v in samples.items()})


def measure(args, prior, prior_sparse):
    rng = torch.Generator().manual_seed(624915)
    pages, block = 8, args.block
    cfg = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD,
                    device_id=args.device, enable_pmu=args.enable_pmu)
    cache = torch.randn((pages, PAGE_ROWS, 1, HEAD_DIM), generator=rng).mul_(.2)
    codes, scales = quantize_mxfp4_cache(cache, 16, "bf16")
    decoded = dequantize_mxfp4_cache(codes, scales, 16, "bf16").bfloat16().reshape(-1, HEAD_DIM)
    query = torch.randn((block, HEAD_TILE, HEAD_DIM), generator=rng).mul_(.2).bfloat16()
    local_kv = torch.randn((TILE + block, HEAD_DIM), generator=rng).mul_(.2).bfloat16().double()
    local_scores = (query.double() @ local_kv.T) * HEAD_DIM ** -.5
    local_context = (local_scores.softmax(-1) @ local_kv).flatten(0, 1).float()
    local_lse = local_scores.logsumexp(-1).reshape(-1, 1).float()
    if args.head_major_swa:
        local_context = local_context.reshape(block, HEAD_TILE, HEAD_DIM).transpose(0, 1).reshape(-1, HEAD_DIM)
        local_lse = local_lse.reshape(block, HEAD_TILE).transpose(0, 1).reshape(-1, 1)
    q = query.flatten(0, 1)
    ids = torch.empty((block, TOPK), dtype=torch.int32)
    lengths = torch.empty((block,), dtype=torch.int32)
    bias = torch.empty((block, TOPK))
    bank = torch.full((block * TOPK, HEAD_DIM), float("nan"), dtype=torch.bfloat16)
    out = torch.empty_like(local_context)
    lse = torch.empty_like(local_lse)
    zeros = torch.zeros((TILE, HEAD_DIM), dtype=torch.bfloat16)
    inputs = (codes.view(torch.uint8), scales, packed_history_lookup("fp4"), ids, lengths, bias, q,
              zeros, local_context, local_lse)
    banks = {"baseline": bank[:TOPK].clone() if args.shared_prefix and prior_sparse else bank,
             "current": bank[:TOPK].clone() if args.shared_prefix else bank}
    kernels = {}
    for name, factory in (("baseline", prior), ("current", None)):
        entry = make_attention(block, pages, factory, ordered_prefix=args.ordered_prefix or args.shared_prefix,
                               shared_prefix=args.shared_prefix and (name == "current" or prior_sparse is not None),
                               sparse_factory=prior_sparse if name == "baseline" and prior_sparse else make_sparse_attention,
                               device_lengths=args.device_lengths, head_major_swa=args.head_major_swa)
        kernels[name] = entry.compile(*inputs, banks[name], out, lse, config=cfg)
    cases = []
    with ChipWorker(cfg) as worker:
        def upload(value):
            return worker.alloc_tensor(value.shape, value.dtype, init=value)

        def copy(host, dev):
            worker.copy_to(dev.data_ptr, host.data_ptr(), host.nbytes)

        def read(dev):
            host = torch.empty(dev.shape, dtype=dev.dtype)
            worker.copy_from(host.data_ptr(), dev.data_ptr, host.nbytes)
            return host

        device_inputs = [upload(value) for value in inputs]
        scratch = {name: upload(value) for name, value in banks.items()}
        results = {name: tuple(upload(value) for value in (out, lse)) for name in kernels}
        mixed = (0, 1, 127, 128, 129, 256, 385, 511)
        distributions = [("scattered", counts) for counts in ((0,), (1,), (73,), mixed, (512,))]
        if args.dense_tiles:
            distributions.extend(("paged_contiguous", counts) for counts in ((73,), (128,), (512,)))
        if args.ordered_prefix:
            distributions = [("paged_contiguous", counts) for counts in ((0,), (1,), (73,), mixed, (512,))]
        if args.shared_prefix:
            counts = (0, 1, 31, 127, 128, 129, 257, 512) if args.prefix_rows is None else (args.prefix_rows,)
            distributions = [("paged_contiguous", (count,)) for count in counts]
        keeps_padding = args.dense_tiles or args.ordered_prefix or args.shared_prefix or prior_sparse is not None
        physical = torch.tensor([3, 0, 6, 2, 1, 7, 4, 5]).unsqueeze(1) * PAGE_ROWS + torch.arange(PAGE_ROWS)
        for layout, counts in distributions:
            lengths.copy_(torch.tensor([counts[row % len(counts)] for row in range(block)], dtype=torch.int32))
            ids.fill_(-1)
            for row, count in enumerate(lengths.tolist()):
                selection = (physical.flatten() if layout == "paged_contiguous"
                             else torch.randperm(pages * PAGE_ROWS, generator=rng))
                ids[row, :count] = selection[:count].int()
            bias.copy_(torch.where(ids >= 0, 0., -1e30))
            for host, dev in zip((ids, lengths, bias), device_inputs[3:6], strict=True):
                copy(host, dev)
            for name, dev in scratch.items():
                copy(banks[name], dev)

            values = decoded[ids.clamp_min(0).long()].double()
            compressed_scores = (query.double() @ values.transpose(1, 2)) * HEAD_DIM ** -.5 + bias[:, None, :]
            combined = torch.cat((local_scores, compressed_scores), dim=-1)
            probs = combined.softmax(-1)
            expected = (
                (probs[..., :TILE + block] @ local_kv + probs[..., TILE + block:] @ values).flatten(0, 1).float(),
                combined.logsumexp(-1).reshape(-1, 1).float(),
            )
            samples = {name: [] for name in kernels}
            order = tuple(kernels)
            for step in range(args.warmup + args.rounds):
                observed = {}
                for name in order if step % 2 == 0 else order[::-1]:
                    result = results[name]
                    start = perf_counter_ns()
                    worker.run(kernels[name], *device_inputs, scratch[name], *result, config=cfg)
                    elapsed = (perf_counter_ns() - start) / 1000
                    if step >= args.warmup:
                        samples[name].append(elapsed)
                    observed[name] = tuple(read(value) for value in result)
                for a, b in zip(observed["baseline"], observed["current"], strict=True):
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (block, counts)

            current = observed["current"]
            for got, want in zip(current, expected, strict=True):
                torch.testing.assert_close(got, want, atol=1e-5, rtol=1.3e-6)
            old_bank, new_bank = (read(scratch[name]).reshape(-1, TOPK, HEAD_DIM) for name in kernels)
            if args.shared_prefix and prior_sparse:
                old_bank = old_bank.expand(block, -1, -1)
            if args.shared_prefix:
                new_bank = new_bank.expand_as(old_bank)
            for token, live in enumerate(lengths.tolist()):
                stop = TOPK if keeps_padding else (live + TILE - 1) // TILE * TILE
                assert torch.equal(old_bank[token, :stop], new_bank[token, :stop])
                assert not new_bank[token, live:stop].count_nonzero()
                assert torch.isnan(new_bank[token, stop:]).all()
            skipped = 0 if keeps_padding else sum(
                TOPK - (v + TILE - 1) // TILE * TILE for v in lengths.tolist()
            ) * HEAD_DIM * bank.element_size()
            cases.append(dict(block=block, layout=layout, lengths=lengths.tolist(), byte_exact=True,
                              dead_rows_untouched=not keeps_padding, skipped_zero_bytes=skipped,
                              scratch_bytes={name: value.nbytes for name, value in banks.items()},
                              max_abs=[float((a - b).abs().max()) for a, b in zip(current, expected, strict=True)],
                              samples_us=samples, median_us={name: median(v) for name, v in samples.items()}))
    if args.trace_log:
        trace_device(cases, args.trace_log, args.warmup, args.rounds)
    return dict(passed=True, block=block, physical_pages=pages, heads_per_rank=HEAD_TILE,
                head_dim=HEAD_DIM, max_selection=TOPK, segment=TILE, seed=624915,
                warmup=args.warmup, rounds=args.rounds, device_produced_lengths=args.device_lengths,
                head_major_swa=args.head_major_swa, cases=cases)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--sparse-baseline", "--shared-schedule-baseline", type=Path,
                   help="Compare sparse Attention schedules using the same FP4 gather and bank layout")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trace-log", type=Path)
    p.add_argument("--device", type=int, default=0)
    layout = p.add_mutually_exclusive_group()
    layout.add_argument("--dense-tiles", action="store_true", help="Compare detected contiguous loads on both layouts")
    layout.add_argument("--ordered-prefix", action="store_true", help="Compare the short Indexer contract using paged prefixes")
    layout.add_argument("--shared-prefix", action="store_true", help="Compare per-query and shared ordered FP4 banks")
    p.add_argument("--block", choices=(4, 8, 16, 32), type=int, required=True)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--rounds", type=int, default=60)
    p.add_argument("--prefix-rows", type=int, help="Isolate a single shared prefix for profiling")
    p.add_argument("--device-lengths", action="store_true", help="Produce lengths on device before gathering")
    p.add_argument("--head-major-swa", action="store_true", help="Use the resident SWA output layout")
    p.add_argument("--enable-pmu", type=int, choices=(0, 2), default=0)
    args = p.parse_args()
    if args.warmup < 1 or args.rounds < 1:
        p.error("Warmup and timed rounds must be positive")
    if args.baseline and (args.shared_prefix or args.sparse_baseline):
        p.error("Choose one historical gather or sparse Attention comparison")
    if not (args.shared_prefix or args.baseline or args.sparse_baseline):
        p.error("Choose a historical baseline or compare shared and per-query banks")
    if args.device_lengths and args.block != 4:
        p.error("--device-lengths exercises the four-row Indexer layout")
    if args.prefix_rows is not None and (not args.shared_prefix or not 0 <= args.prefix_rows <= TOPK):
        p.error("--prefix-rows requires --shared-prefix and a length in 0..512")
    prior = None
    if args.baseline:
        name = "models.deepseek_v4_1_flash_a3.orthrus_draft._history_baseline"
        spec = spec_from_file_location(name, args.baseline)
        baseline = module_from_spec(spec)
        sys.modules[name] = baseline
        spec.loader.exec_module(baseline)
        prior = baseline.make_packed_history_gather
    prior_sparse = None
    if args.sparse_baseline:
        name = "models.deepseek_v4_1_flash_a3.orthrus_draft._sparse_baseline"
        spec = spec_from_file_location(name, args.sparse_baseline)
        baseline = module_from_spec(spec)
        spec.loader.exec_module(baseline)
        prior_sparse = baseline.make_sparse_attention
    torch.set_num_threads(2)
    report = measure(args, prior, prior_sparse)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(passed=True, block=args.block, cases=len(report["cases"]))), flush=True)


if __name__ == "__main__":
    main()
