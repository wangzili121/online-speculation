#!/usr/bin/env python3
"""Measure and verify the current A3 Draft Q-A/KV, Q-B, RMSNorm and RoPE chain."""

import argparse
from dataclasses import asdict
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from models.deepseek_v4_1_flash_a3.config import FLASH, TP_SIZE
from models.deepseek_v4_1_flash_a3.orthrus_draft.projections import (
    make_packed_draft_qkv, pack_draft_input_projection,
)
from models.deepseek_v4_1_flash_a3.qkv_proj_rope import golden_rope_tail
from models.deepseek_v4_1_flash_a3.rmsnorm import golden_rms_norm
from models.deepseek_v4_1_flash_a3.weights import Checkpoint, ResidentWeights
from pypto.backend import BackendType
from pypto.runtime import ChipWorker, ExecutionMode, RunConfig

from benchmark_dsv41_a3_compressed_history import trace_device


def reference(x, weights, cosine, sine, heads):
    source = x.float()
    q = golden_rms_norm((source @ weights["wq_a"].float()).bfloat16(), weights["q_norm"])
    raw = (q.float() @ weights["wq_b"].float()).bfloat16().reshape(len(x), heads, FLASH.head_dim)
    kv = golden_rms_norm((source @ weights["wkv"].float()).bfloat16(), weights["kv_norm"])
    return q, golden_rope_tail(raw, cosine, sine).flatten(1), golden_rope_tail(kv, cosine, sine)


def measure(args):
    spec = spec_from_file_location("models.deepseek_v4_1_flash_a3.orthrus_draft._qkv_prior", args.baseline)
    base = module_from_spec(spec)
    spec.loader.exec_module(base)
    factories = {"baseline": base.make_packed_draft_qkv, "candidate": make_packed_draft_qkv}
    model = asdict(FLASH)
    heads, dim = FLASH.num_attention_heads // TP_SIZE, FLASH.head_dim
    config = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD,
                       device_id=args.device)
    checkpoint = Checkpoint(args.checkpoint)
    weight_bank = ResidentWeights(checkpoint)
    cases = []
    with ChipWorker(config) as worker:
        for layer in (0, FLASH.num_hidden_layers - 1):
            weights = {}
            prefix = f"layers.{layer}.attn."
            for name in ("wq_a", "wq_b", "wkv"):
                shard = slice(0, heads * dim) if name == "wq_b" else None
                payload, scale = weight_bank.projection(prefix + name, output_slice=shard)
                weights[name] = (payload.float() * scale).bfloat16().contiguous()
            for name in ("q_norm", "kv_norm"):
                weights[name] = checkpoint.tensor(prefix + name + ".weight")
            x = weight_bank.lookup_rows(torch.arange(150, 150 + args.capacity))
            phase = torch.randn(args.capacity, FLASH.qk_rope_head_dim // 2,
                                generator=torch.Generator().manual_seed(41131))
            cosine, sine = phase.cos(), phase.sin()
            host = (x, pack_draft_input_projection(weights), weights["q_norm"], weights["wq_b"],
                    weights["kv_norm"], cosine, sine)
            output_template = tuple(torch.full((args.capacity, width), float("nan"), dtype=torch.bfloat16)
                                    for width in (FLASH.q_lora_rank, heads * dim, dim))
            programs = {name: factory(model, capacity=args.capacity, tp=TP_SIZE).compile(
                *host, *output_template, args.capacity, config=config,
            ) for name, factory in factories.items()}
            inputs = tuple(worker.alloc_tensor(v.shape, v.dtype, init=v) for v in host)
            outputs = {name: tuple(worker.alloc_tensor(v.shape, v.dtype, init=v) for v in output_template)
                       for name in factories}
            for active in ((16, 8, 4, 7) if args.capacity == 16 else (32, 16, 7)):
                timings = {name: [] for name in factories}
                order = tuple(factories)
                for step in range(args.warmup + args.rounds):
                    actual = {}
                    for name in order if step % 2 == 0 else order[::-1]:
                        start = perf_counter_ns()
                        worker.run(programs[name], *inputs, *outputs[name], active, config=config)
                        elapsed = (perf_counter_ns() - start) / 1000
                        if step >= args.warmup:
                            timings[name].append(elapsed)
                        host_rows = [torch.empty_like(v) for v in output_template]
                        for out, dev in zip(host_rows, outputs[name], strict=True):
                            worker.copy_from(out.data_ptr(), dev.data_ptr, out.nbytes)
                        actual[name] = host_rows
                    for baseline, candidate in zip(actual["baseline"], actual["candidate"], strict=True):
                        assert torch.equal(baseline[:active].view(torch.uint8), candidate[:active].view(torch.uint8)), (
                            layer, active,
                        )
                    assert not actual["candidate"][-1][active:].count_nonzero()
                errors = []
                for observed, expected in zip(actual["candidate"],
                                              reference(x[:active], weights, cosine[:active], sine[:active], heads),
                                              strict=True):
                    reference_fp32 = expected.float()
                    difference = (observed[:active].float() - reference_fp32).abs()
                    outliers = float((difference > 0.002 + 0.01 * reference_fp32.abs()).float().mean())
                    relative = float(difference.norm() / reference_fp32.norm().clamp_min(1e-30))
                    assert outliers <= 0.005 and relative <= 0.005, (layer, active, outliers, relative)
                    errors.append(dict(relative_l2=relative, outlier_fraction=outliers, max_abs=float(difference.max())))
                cases.append(dict(layer=layer, active=active, byte_exact=True, kv_tail_zero=True, errors=errors,
                                  median_us={k: median(v) for k, v in timings.items()}, samples_us=timings))
            for value in (*inputs, *(t for group in outputs.values() for t in group)):
                worker.free_tensor(value)
    return dict(passed=True, capacity=args.capacity, heads=heads, dim=dim, rank=0, warmup=args.warmup,
                rounds=args.rounds, checkpoint=args.checkpoint.name, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trace-log", type=Path)
    parser.add_argument("--capacity", type=int, choices=(16, 32), required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=24)
    args = parser.parse_args()
    torch.set_num_threads(3)
    report = measure(args)
    if args.trace_log:
        trace_device(report["cases"], args.trace_log, args.warmup, args.rounds)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(passed=True, capacity=args.capacity, cases=len(report["cases"]))))


if __name__ == "__main__":
    main()
