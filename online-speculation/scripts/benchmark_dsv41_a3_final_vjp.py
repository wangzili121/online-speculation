#!/usr/bin/env python3
"""Pair resident A3 final RMSNorm and mHC reverse kernels at the real model width."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from models.deepseek_v4_1_flash_a3.config import FLASH, MAX_LOGIT_ROWS
from models.deepseek_v4_1_flash_a3.orthrus_draft.online.final_vjp import make_packed_final_vjp
from pypto.backend import BackendType
from pypto.ir import DistributedConfig
from pypto.runtime import ExecutionMode, RunConfig, StackedDeviceTensor
from pypto.runtime.distributed_runner import DistributedWorker

from benchmark_dsv41_a3_compressed_history import trace_device


def golden(streams, mix, gamma, incoming, epsilon):
    weighted = streams * mix.unsqueeze(-1)
    collapsed = ((weighted[:, 0] + weighted[:, 1]) + (weighted[:, 2] + weighted[:, 3]))
    x = collapsed.bfloat16().double()
    weighted_grad = incoming.double() * gamma.double()
    inv = (x.square().mean(dim=-1, keepdim=True) + epsilon).rsqrt()
    grad = weighted_grad * inv - x * inv.pow(3) * (x * weighted_grad).mean(dim=-1, keepdim=True)
    return (grad.unsqueeze(1) * mix.double().unsqueeze(-1),
            (grad.unsqueeze(1) * streams.double()).sum(dim=-1))


def load_baseline(name, path):
    spec = spec_from_file_location(f"models.deepseek_v4_1_flash_a3.orthrus_draft.online._{name}", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def upload(runtime, host):
    dev = runtime.alloc_tensor(host.shape, host.dtype, init=host, worker_id=0)
    return StackedDeviceTensor([dev], (1, *host.shape), (0,))


def read(runtime, shards):
    dev = shards.shards[0]
    host = torch.empty(dev.shape, dtype=dev.dtype)
    runtime.copy_from(host.data_ptr(), dev.data_ptr, host.nbytes, worker_id=0)
    return host


def measure(args):
    before = load_baseline("final_vjp", args.baseline)
    rows, width, copies, eps = MAX_LOGIT_ROWS, FLASH.hidden_size, FLASH.hc_mult, FLASH.rms_norm_eps
    config = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD,
                       distributed_config=DistributedConfig(device_ids=[args.device], num_sub_workers=0))
    if args.intermediate_baseline:
        return measure_intermediate(args, config, before)
    baseline_block = max(rows, args.block)
    graphs = {
        "baseline": before.make_packed_final_vjp(rows, width, copies, 1, 1, eps,
                                                 output_rows=baseline_block).compile(config=config),
        "active_rows": make_packed_final_vjp(rows, width, copies, 1, 1, eps,
                                             output_rows=args.block).compile(config=config),
    }
    rng = torch.Generator().manual_seed(77143)
    streams = torch.randn((rows, copies, width), generator=rng)
    mix = torch.rand((rows, copies), generator=rng)
    gamma = torch.randn((width,), generator=rng).bfloat16()
    incoming = torch.randn((rows, width), generator=rng)
    cases = []
    with DistributedWorker(list(graphs.values()), config, persistent=True) as runtime:
        inputs = tuple(upload(runtime, host) for host in (streams, mix, gamma, incoming))
        active_capacity = min(rows, args.block)
        # Use narrower activation and output views only when the draft block is narrower than the LM-head buffer.
        candidate_inputs = (upload(runtime, streams[:active_capacity]), upload(runtime, mix[:active_capacity]), *inputs[2:])
        order = tuple(graphs)
        bindings = {"baseline": inputs, "active_rows": candidate_inputs}
        outputs = {name: (upload(runtime, torch.full((block, copies, width), float("nan"))),
                          upload(runtime, torch.full((block, 16), float("nan"))))
                   for name, block in zip(order, (baseline_block, args.block), strict=True)}
        for active in dict.fromkeys((active_capacity, 7, 1, active_capacity - 1, 3)):
            effective = incoming.clone()
            effective[active:].zero_()
            runtime.copy_to(inputs[-1].shards[0].data_ptr, effective.data_ptr(), effective.nbytes, worker_id=0)
            samples = {name: [] for name in order}
            errors = None
            for step in range(args.warmup + args.rounds):
                results = {}
                for name in order if step % 2 == 0 else order[::-1]:
                    suffix = (0, active) if name == "active_rows" else (0,)
                    start = perf_counter_ns()
                    runtime.run(graphs[name], *bindings[name], *outputs[name], *suffix, config=config)
                    elapsed = (perf_counter_ns() - start) / 1000
                    if step >= args.warmup:
                        samples[name].append(elapsed)
                    results[name] = tuple(read(runtime, value) for value in outputs[name])
                for baseline, candidate in zip(results["baseline"], results["active_rows"], strict=True):
                    assert torch.equal(baseline[:active].view(torch.uint8), candidate[:active].view(torch.uint8))
                    assert not candidate[active:].count_nonzero()
                if errors is None:
                    observed = results["active_rows"]
                    reference = golden(streams, mix, gamma, effective, eps)
                    got = observed[0][:active], observed[1][:active, :copies]
                    wanted = [value[:active].float() for value in reference]
                    assert not observed[1][:, copies:].count_nonzero()
                    for actual, expected in zip(got, wanted, strict=True):
                        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=5e-5)
                    errors = [float((actual - expected).abs().max())
                              for actual, expected in zip(got, wanted, strict=True)]
            cases.append(dict(active_rows=active, live_byte_exact=True, inactive_zero=True, max_abs=errors,
                              median_us={name: median(values) for name, values in samples.items()},
                              samples_us=samples))
    return dict(passed=True, block=args.block, baseline_block=baseline_block, capacity=rows, hidden=width, streams=copies,
                warmup=args.warmup, rounds=args.rounds, seed=77143, cases=cases)


def measure_intermediate(args, config, before):
    from models.deepseek_v4_1_flash_a3.orthrus_draft.online.attention_input_vjp import make_packed_attn_input_vjp

    prior = load_baseline("attention_input_vjp", args.intermediate_baseline)
    prior.make_packed_head_norm_vjp = before.make_packed_head_norm_vjp
    block, layers, width, copies = args.block, 4, FLASH.hidden_size, FLASH.hc_mult
    graphs = {name: factory(block, layers, FLASH, 1, 1).compile(config=config)
              for name, factory in (("baseline", prior.make_packed_attn_input_vjp),
                                    ("fused", make_packed_attn_input_vjp))}
    rng = torch.Generator().manual_seed(77144)
    saved = torch.randn((layers * block * copies, width), generator=rng)
    mixes = torch.rand((layers * block, 32), generator=rng)
    gamma = torch.randn(width, generator=rng).bfloat16()
    incoming = torch.randn((block, width), generator=rng)
    direct = torch.randn((block * copies, width), generator=rng)
    cases = []
    with DistributedWorker(list(graphs.values()), config, persistent=True) as runtime:
        inputs = [upload(runtime, x) for x in (saved, mixes, gamma, incoming, direct)]
        outputs = [upload(runtime, torch.empty(shape)) for shape in ((block, copies, width), (block, 16))]
        for slot in (0, 2, 3):
            samples = {name: [] for name in graphs}
            order = tuple(samples)
            for step in range(args.warmup + args.rounds):
                observed = {}
                for name in order if step % 2 == 0 else order[::-1]:
                    start = perf_counter_ns()
                    runtime.run(graphs[name], *inputs, *outputs, 0, slot, config=config)
                    elapsed = (perf_counter_ns() - start) / 1000
                    if step >= args.warmup:
                        samples[name].append(elapsed)
                    observed[name] = [read(runtime, x) for x in outputs]
                for baseline, fused in zip(observed["baseline"], observed["fused"], strict=True):
                    assert torch.equal(baseline.view(torch.uint8), fused.view(torch.uint8))
            live = slice(slot * block, (slot + 1) * block)
            dx, dc = golden(saved.reshape(layers * block, copies, width)[live], mixes[live, :copies],
                            gamma, incoming, FLASH.rms_norm_eps)
            expected = ((dx + direct.reshape(block, copies, width)).float(), dc.float())
            actual = observed["fused"][0], observed["fused"][1][:, :copies]
            for value, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(value, reference, rtol=2e-5, atol=5e-5)
            errors = [float((value - reference).abs().max()) for value, reference in zip(actual, expected, strict=True)]
            cases.append(dict(slot=slot, byte_exact=True, max_abs=errors, samples_us=samples,
                              median_us={name: median(values) for name, values in samples.items()}))
    return dict(passed=True, stage="intermediate_attention_input", block=block, last_layers=layers,
                hidden=width, streams=copies, warmup=args.warmup, rounds=args.rounds, seed=77144, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--intermediate-baseline", type=Path, help="Measure the last-4 residual VJP instead")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trace-log", type=Path)
    parser.add_argument("--block", type=int, choices=(8, 16, 32), required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=30)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = measure(args)
    if args.trace_log:
        trace_device(result["cases"], args.trace_log, args.warmup, args.rounds)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(passed=True, block=args.block, cases=len(result["cases"]))))


if __name__ == "__main__":
    main()
