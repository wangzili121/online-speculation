#!/usr/bin/env python3
"""Check the packed routed-expert VJP with native A3 W8A8 checkpoint matrices."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--a3-baseline", type=Path, help="Pair the current A3 VJP with this pinned expert_vjp.py")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    if args.rounds < 1 or args.warmup < 1:
        parser.error("Require positive warmup and timed round counts")
    if not args.compile_only and args.checkpoint is None:
        parser.error("Pass a W8A8 checkpoint to run numerical validation")

    import torch
    if args.a3_baseline:
        from importlib.util import module_from_spec, spec_from_file_location
        from models.deepseek_v4_1_flash_a3.orthrus_draft.online.expert_vjp import (
            make_packed_expert_vjp, packed_expert_vjp_reference,
        )
        spec = spec_from_file_location(
            "models.deepseek_v4_1_flash_a3.orthrus_draft.online._expert_baseline", args.a3_baseline,
        )
        baseline = module_from_spec(spec)
        spec.loader.exec_module(baseline)
    else:
        from blockspec.dsv41_packed_expert_vjp import make_packed_expert_vjp, packed_expert_vjp_reference
    from models.deepseek_v4_1_flash_a3.config import FLASH
    from models.deepseek_v4_1_flash_a3.expert_routed import golden_expert_routed
    from models.deepseek_v4_1_flash_a3.gemm import golden_activation_int8
    from models.deepseek_v4_1_flash_a3.weights import Checkpoint, ResidentWeights
    from pypto.backend import BackendType
    from pypto.ir import DistributedConfig
    from pypto.runtime import ExecutionMode, RunConfig
    from pypto.runtime.distributed_runner import DistributedWorker
    from simpler_setup.log_config import configure_logging

    torch.set_num_threads(4)
    configure_logging("warn")
    rows, hidden, intermediate, limit = 16, FLASH.hidden_size, FLASH.moe_intermediate_size, FLASH.swiglu_limit
    config = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD,
                       distributed_config=DistributedConfig(device_ids=[args.device], num_sub_workers=0))
    graph = make_packed_expert_vjp(rows, hidden, intermediate, limit).compile(config=config)
    if args.compile_only:
        print(json.dumps(dict(passed=True, compiled=True, executed=False)))
        return

    variants = {"current": graph}
    if args.a3_baseline:
        variants["baseline"] = baseline.make_packed_expert_vjp(rows, hidden, intermediate, limit).compile(config=config)
    generator = torch.Generator().manual_seed(57131)
    weights = ResidentWeights(Checkpoint(args.checkpoint))
    cases = []
    with DistributedWorker(list(variants.values()), config, persistent=True) as runtime:
        def upload(value):
            return runtime.alloc_tensor(value.shape, value.dtype, init=value, worker_id=0)

        dx = torch.zeros(rows, hidden)
        dr = torch.zeros(rows, 16)
        outputs = [upload(item) for item in (dx, dr)]
        cases_to_run = ((39, 0, 1), (39, 247, 7))
        if args.a3_baseline:
            cases_to_run += ((39, 247, 16),)
        for layer, expert, active in cases_to_run:
            stem = f"layers.{layer}.ffn.experts.{expert}"
            projections = [weights.projection(f"{stem}.{name}", output_major=True) for name in ("w1", "w3", "w2")]
            matrices = [item for pair in projections for item in pair]
            x = torch.randn((rows, hidden), dtype=torch.bfloat16, generator=generator)
            dy = torch.randn((rows, hidden), generator=generator) * .2
            route = torch.zeros(rows, 16)
            route[:active, :1] = torch.linspace(.05, .7, active).reshape(-1, 1)
            if active > 1:
                route[0, 0] = 0
            expected_output, expected_dx, expected_dr = packed_expert_vjp_reference(
                x[:active], dy[:active], route[:active, :1], *matrices, limit=limit)
            quantized = golden_activation_int8(x[:active])
            scale = x[:active].float().abs().amax(-1, keepdim=True).mul(1 / 127).clamp_min(1e-30)
            native_weights = matrices if args.a3_baseline else [
                part for weight, scales in projections for part in (weight.T, scales)
            ]
            native = golden_expert_routed(quantized, scale, route[:active, :1], *native_weights)
            torch.testing.assert_close(expected_output, native.float(), atol=0, rtol=0)
            device_inputs = [upload(obj) for obj in (x, dy, route, *matrices)]
            elapsed = {tag: [] for tag in variants}
            saved = None
            order = tuple(variants)
            for step in range(args.warmup + args.rounds):
                for tag in order if step % 2 == 0 else order[::-1]:
                    start = perf_counter()
                    runtime.run(variants[tag], *device_inputs, *outputs, active, config=config)
                    if step >= args.warmup:
                        elapsed[tag].append((perf_counter() - start) * 1000)
                    for dest, source in zip((dx, dr), outputs, strict=True):
                        runtime.copy_from(dest.data_ptr(), source.data_ptr, dest.nbytes, worker_id=0)
                    if saved is None:
                        saved = (dx.clone(), dr.clone())
                    if args.a3_baseline:
                        for dest, expected in zip((dx, dr), saved, strict=True):
                            assert torch.equal(dest.view(torch.uint8), expected.view(torch.uint8)), (
                                expert, active, tag, float((dest - expected).abs().max()),
                            )
            assert not torch.count_nonzero(dx[active:]) and not torch.count_nonzero(dr[active:, 0])
            if active > 1:
                assert not torch.count_nonzero(dx[0]) and dr[0, 0] != 0
            metrics = {}
            for name, observed, expected in (("expert_input", dx[:active], expected_dx),
                                              ("route_weight", dr[:active, :1], expected_dr)):
                delta = (observed - expected).double()
                rel = float(delta.norm() / expected.double().norm())
                metrics[name] = dict(relative_l2=rel, max_abs=float(delta.abs().max()))
                assert rel < .006, (layer, expert, name, metrics[name])
            cases.append(dict(layer=layer, expert=expert, active_rows=active, native_golden_byte_exact=True,
                              warm_median_ms=median(elapsed["current"]), metrics=metrics))
            if args.a3_baseline:
                cases[-1].update(samples_ms=elapsed, median_ms={tag: median(values) for tag, values in elapsed.items()},
                                 repeated_byte_exact=True)
    print(json.dumps(dict(passed=True, compiled=True, executed=True, checkpoint=str(args.checkpoint), cases=cases)))


if __name__ == "__main__":
    main()
