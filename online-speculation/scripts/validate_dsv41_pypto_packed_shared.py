#!/usr/bin/env python3
"""Check shared-expert input gradients against the native W8A8 forward reference."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--a3-baseline", type=Path)
    parser.add_argument("--rows", type=int, choices=(16, 32), default=16)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace-log", type=Path)
    args = parser.parse_args()
    if min(args.warmup, args.rounds) < 1 or (args.trace_log and not args.a3_baseline):
        parser.error("Use positive sample counts and provide a baseline for paired device tracing")
    if args.checkpoint is None and not args.compile_only:
        parser.error("Pass the real W8A8 checkpoint for numerical validation")

    import torch
    from blockspec.dsv41_packed_expert_vjp import packed_expert_vjp_reference
    from models.deepseek_v4_1_flash_a3.config import FLASH, SHARED_NZ_PANEL
    from models.deepseek_v4_1_flash_a3.expert_shared import golden_expert_shared
    from models.deepseek_v4_1_flash_a3.gemm import golden_activation_int8
    from models.deepseek_v4_1_flash_a3.weights import Checkpoint, ResidentWeights, pack_projection_int8_nz
    from pypto.backend import BackendType
    from pypto.ir import DistributedConfig
    from pypto.runtime import ExecutionMode, RunConfig
    from pypto.runtime.distributed_runner import DistributedWorker
    from simpler_setup.log_config import configure_logging

    if args.a3_baseline:
        from models.deepseek_v4_1_flash_a3.orthrus_draft.online.shared_expert_vjp import make_packed_shared_expert_vjp

        spec = spec_from_file_location(
            "models.deepseek_v4_1_flash_a3.orthrus_draft.online._shared_baseline", args.a3_baseline,
        )
        prior = module_from_spec(spec)
        spec.loader.exec_module(prior)
        factories = {"baseline": prior.make_packed_shared_expert_vjp, "current": make_packed_shared_expert_vjp}
    else:
        from blockspec.dsv41_packed_shared_expert import make_packed_shared_expert_vjp

        factories = {"current": make_packed_shared_expert_vjp}
    configure_logging("info" if args.trace_log else "warn")
    torch.set_num_threads(4)
    rows, hidden, inter = args.rows, FLASH.hidden_size, FLASH.moe_intermediate_size
    config = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD,
                       distributed_config=DistributedConfig(device_ids=[args.device], num_sub_workers=0))
    graphs = {name: factory(rows, hidden, inter, FLASH.swiglu_limit).compile(config=config)
              for name, factory in factories.items()}
    if args.compile_only:
        print(json.dumps(dict(passed=True, compiled=True, executed=False)))
        return
    weights = ResidentWeights(Checkpoint(args.checkpoint))
    generator = torch.Generator().manual_seed(87103)
    cases = []
    with DistributedWorker(list(graphs.values()), config, persistent=True) as runtime:
        def upload(tensor):
            return runtime.alloc_tensor(tensor.shape, tensor.dtype, init=tensor, worker_id=0)

        counts = ((39, (1, 2, 7, rows)), (36, (7,))) if args.a3_baseline else ((39, (1, 7)), (36, (7,)))
        for layer, active_counts in counts:
            stem = f"layers.{layer}.ffn.shared_experts"
            w1, s1 = weights.projection(stem + ".w1", output_major=True)
            w3, s3 = weights.projection(stem + ".w3", output_major=True)
            w2, s2 = weights.projection(stem + ".w2", output_major=True)
            paired = torch.stack((w1.reshape(-1, SHARED_NZ_PANEL, hidden),
                                  w3.reshape(-1, SHARED_NZ_PANEL, hidden)), dim=1).reshape(-1, hidden).T
            bank = [upload(value) for value in (pack_projection_int8_nz(paired).reshape(-1, 32), s1, s3,
                                                pack_projection_int8_nz(w2.T).reshape(-1, 32), s2)]
            value = torch.randn(rows, hidden, dtype=torch.bfloat16, generator=generator)
            gradient = torch.randn(rows, hidden, generator=generator) * .1
            dx = torch.zeros_like(gradient)
            x_device, d_device, dx_device = [upload(value) for value in (value, gradient, dx)]
            for active in active_counts:
                times = {name: [] for name in graphs}
                order = tuple(graphs)
                measured = {}
                for step in range(args.warmup + args.rounds):
                    for name in order if step % 2 == 0 else order[::-1]:
                        start = perf_counter()
                        runtime.run(graphs[name], x_device, d_device, *bank, dx_device, active, config=config)
                        if step >= args.warmup:
                            times[name].append((perf_counter() - start) * 1000)
                        if step in (args.warmup, args.warmup + args.rounds - 1):
                            runtime.copy_from(dx.data_ptr(), dx_device.data_ptr, dx.nbytes, worker_id=0)
                            if name in measured:
                                assert torch.equal(dx.view(torch.uint8), measured[name].view(torch.uint8))
                            measured[name] = dx.clone()

                x = value[:active]
                exact, reference, _ = packed_expert_vjp_reference(x, gradient[:active], torch.ones(active, 1),
                                                                 w1, s1, w3, s3, w2, s2, FLASH.swiglu_limit)
                qx = golden_activation_int8(x)
                scale = (x.float().abs().amax(-1, keepdim=True) * (1 / 127)).clamp_min(1e-30)
                output = golden_expert_shared(qx, scale, w1.T, s1, w3.T, s3, w2.T, s2)
                torch.testing.assert_close(exact, output.float(), atol=0, rtol=0)
                current = measured["current"]
                delta = (reference - current[:active]).double()
                error = float(delta.norm() / reference.double().norm())
                assert error < .006 and not torch.count_nonzero(current[active:]), (layer, active, error)
                cases.append(dict(layer=layer, active_rows=active, native_golden_byte_exact=True,
                                  relative_l2=error, max_abs=float(delta.abs().max()),
                                  warm_median_ms=median(times["current"])))
                if args.a3_baseline:
                    assert torch.equal(current.view(torch.uint8), measured["baseline"].view(torch.uint8))
                    cases[-1].update(baseline_byte_exact=True, samples_ms=times,
                                     median_ms={name: median(samples) for name, samples in times.items()})
    if args.trace_log:
        from benchmark_dsv41_a3_compressed_history import trace_device

        trace_device(cases, args.trace_log, args.warmup, args.rounds)
    report = dict(passed=True, compiled=True, executed=True, checkpoint=args.checkpoint.name, rows=rows,
                  hidden=hidden, intermediate=inter, warmup=args.warmup, rounds=args.rounds, cases=cases)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    else:
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
