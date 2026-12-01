#!/usr/bin/env python3
"""Validate the packed FFN mHC VJP against the original checkpoint and FP64 autograd."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0")
    parser.add_argument("--fixture-tp", type=int, default=1, choices=(1, 2, 4))
    parser.add_argument("--block", type=int, default=32, choices=(8, 16, 32))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--a3-lib-baseline", type=Path, help="Compare with the prior A3 Lib online module directory")
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--trace-log", type=Path)
    args = parser.parse_args()
    devices = [int(value) for value in args.devices.split(",")]
    block, tp, world = args.block, args.fixture_tp, len(devices)
    if (len(set(devices)) != world or world % tp or args.rounds < 1
            or args.checkpoint is None and not args.compile_only):
        parser.error("Use distinct devices in complete TP groups and supply a checkpoint for execution")
    if args.trace_log and (not args.a3_lib_baseline or world != 1 or args.compile_only):
        parser.error("The device-window trace requires the single-device A3 Lib pair")

    import torch
    if args.a3_lib_baseline:
        from models.deepseek_v4_1_flash_a3.orthrus_draft.ffn_tape import PackedFFNPostGradient, packed_ffn_tape_shapes
        from models.deepseek_v4_1_flash_a3.orthrus_draft.online import ffn_mhc_vjp
        from models.deepseek_v4_1_flash_a3.orthrus_draft.online.ffn_input_vjp import PackedFFNInputGradient
        from models.deepseek_v4_1_flash_a3.orthrus_draft.online.ffn_mhc_vjp import (
            PackedFFNMHCVJP, make_packed_ffn_mhc_vjp,
        )
    else:
        from blockspec.dsv41_packed_ffn_input_vjp import PackedFFNInputGradient
        from blockspec.dsv41_packed_ffn_mhc_vjp import PackedFFNMHCVJP, make_packed_ffn_mhc_vjp
        from blockspec.dsv41_packed_ffn_tape import PackedFFNPostGradient, packed_ffn_tape_shapes
    from models.deepseek_v4_1_flash_a3.config import FLASH as model
    from models.deepseek_v4_1_flash_a3.weights import Checkpoint
    from pypto.backend import BackendType
    from pypto.ir import DistributedConfig
    from pypto.runtime import ExecutionMode, RunConfig, StackedDeviceTensor
    from pypto.runtime.distributed_runner import DistributedWorker
    from simpler_setup.log_config import configure_logging

    if not args.trace_log:
        configure_logging("warn")
    torch.set_num_threads(4)
    dp, last_layers = world // tp, 4
    hidden, copies, channels = model.hidden_size, model.hc_mult, model.mix_hc
    ranks, owners = tuple(range(world)), tuple(range(0, world, tp))
    config = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD,
                       distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0))
    graph = make_packed_ffn_mhc_vjp(block, last_layers, model, dp, tp).compile(config=config)
    programs = {"current": graph}
    if args.a3_lib_baseline:
        def load(filename):
            spec = spec_from_file_location(ffn_mhc_vjp.__package__ + "._baseline_" + filename,
                                           args.a3_lib_baseline / (filename + ".py"))
            module = module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            return module

        previous = load("ffn_mhc_vjp")
        previous.make_packed_mhc_projection_vjp = load("mhc_vjp").make_packed_mhc_projection_vjp
        programs["baseline"] = previous.make_packed_ffn_mhc_vjp(block, last_layers, model, dp, tp).compile(config=config)
    if args.compile_only:
        print(json.dumps(dict(passed=True, compiled=True, block=block, tp=tp, dp=dp,
                              last_layers=last_layers)))
        return

    checkpoint = Checkpoint(args.checkpoint)
    weights = {name: torch.stack([checkpoint.tensor(f"layers.{layer}.{name}").float() for layer in (36, 39)])
               for name in ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base")}
    generator = torch.Generator().manual_seed(659412)
    tensor_specs = packed_ffn_tape_shapes(block, last_layers, tp, hidden, copies)
    tape_residual = torch.randn(dp, *tensor_specs["ffn_tape_residual"][0], generator=generator) * .2
    tape_mix = torch.randn(dp, *tensor_specs["ffn_tape_mixes"][0], generator=generator) * .1
    post_dx = torch.randn(dp, block * copies, hidden, generator=generator) * .05
    post_dmix = torch.randn(dp, block, 32, generator=generator) * .1
    collapsed_dx = torch.randn(world, block, hidden, generator=generator) * .05
    first_layer = -2
    fixtures = ((owners[0], 1, 1, "all"), (owners[-1], 7, 0, "gate"),
                (owners[0], block, 1, "all"))
    cases = []

    with DistributedWorker(list(programs.values()), config, persistent=True, reset_persistent_windows=False) as runtime:
        def upload(value, rank):
            return runtime.alloc_tensor(value.shape, value.dtype, init=value, worker_id=rank)

        def stacked(values, worker_ids):
            return StackedDeviceTensor([upload(value, rank) for value, rank in zip(values, worker_ids, strict=True)],
                                       values.shape, worker_ids)

        def read(allocation, rank):
            host = torch.empty(allocation.shape, dtype=allocation.dtype)
            runtime.copy_from(host.data_ptr(), allocation.data_ptr, host.nbytes, worker_id=rank)
            return host

        tapes = [{} for _ in ranks]
        banks = [{} for _ in ranks]
        for replica, owner in enumerate(owners):
            tapes[owner] = {
                "ffn_tape_residual": upload(tape_residual[replica], owner),
                "ffn_tape_mixes": upload(tape_mix[replica], owner),
            }
            banks[owner] = {name: upload(value, owner) for name, value in weights.items()}
        post = SimpleNamespace(owners=owners, outputs=None)
        ffn = SimpleNamespace(output=None)
        seeded_mix = stacked(post_dmix, owners)
        source_dx = {
            "all": (post_dx, collapsed_dx),
            "gate": (torch.zeros_like(post_dx), torch.zeros_like(collapsed_dx)),
        }
        device_dx = {mode: (stacked(direct, owners), stacked(collapsed, ranks))
                     for mode, (direct, collapsed) in source_dx.items()}
        proposer = SimpleNamespace(runtime=runtime, config=config, ranks=tapes, last_layers=last_layers, block=block)
        actor_model = SimpleNamespace(num_hidden_layers=first_layer + last_layers, hidden_size=hidden, hc_mult=copies)
        mhc = PackedFFNMHCVJP(proposer, post, ffn, graph, banks, actor_model)

        for owner, active, layer, mode in fixtures:
            residual_dx, norm_dx = source_dx[mode]
            direct, ffn.output = device_dx[mode]
            post.outputs = (None, direct, seeded_mix)
            replica, slot = owner // tp, layer - first_layer
            student = SimpleNamespace(ffn_tape={owner: tapes[owner]})
            before = PackedFFNPostGradient(owner, layer, active, None, post.outputs[1].shards[replica],
                                           post.outputs[2].shards[replica], 0.)
            after = PackedFFNInputGradient(owner, layer, active, ffn.output.shards[owner], 0.)
            if args.a3_lib_baseline:
                warmup = 5
                samples_ms = {name: [] for name in programs}
                order = tuple(programs)
                outputs = {}
                for step in range(warmup + args.rounds):
                    for name in order if step % 2 == 0 else order[::-1]:
                        mhc.graph = programs[name]
                        sample = mhc(student, before, after)
                        if step >= warmup:
                            samples_ms[name].append(1000 * sample.seconds)
                        if step == warmup + args.rounds - 1:
                            outputs[name] = (read(sample.streams, owner), read(sample.premix, owner))
                streams, premix = outputs["current"]
                assert all(torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                           for a, b in zip(outputs["current"], outputs["baseline"], strict=True))
                timing = dict(warmup=warmup, rounds=args.rounds, samples_ms=samples_ms, byte_exact=True,
                              median_ms={name: median(vals) for name, vals in samples_ms.items()})
            else:
                samples = [mhc(student, before, after) for _ in range(8)]
                streams = read(samples[-1].streams, owner)
                premix = read(samples[-1].premix, owner)
                timing = dict(warm_median_ms=1000 * median(value.seconds for value in samples[1:]))
            streams = streams.reshape(block, copies, hidden)

            x = tape_residual[replica].reshape(last_layers, block, copies, hidden)[slot, :active]
            x = x.double().requires_grad_(True)
            a = tape_mix[replica, slot * block:slot * block + active, :copies].double().requires_grad_(True)
            flat = x.flatten(1)
            function, scale, bias = (matrix[layer].double() for matrix in weights.values())
            inv = torch.rsqrt(flat.square().mean(-1, keepdim=True) + model.rms_norm_eps)
            packed = (flat @ function.T) * inv
            pre, post_gate, residual = packed.split((copies, copies, copies * copies), dim=-1)
            b1, b2, b3 = bias.split((copies, copies, copies * copies))
            pre = torch.sigmoid(pre * scale[0] + b1) + model.hc_eps
            post_gate = 2 * torch.sigmoid(post_gate * scale[1] + b2)
            residual = (residual * scale[2] + b3).reshape(-1, copies, copies).softmax(-1) + model.hc_eps
            residual = residual / (residual.sum(-2, keepdim=True) + model.hc_eps)
            for _ in range(model.hc_sinkhorn_iters - 1):
                residual = residual / (residual.sum(-1, keepdim=True) + model.hc_eps)
                residual = residual / (residual.sum(-2, keepdim=True) + model.hc_eps)
            collapsed = (x * a.unsqueeze(-1)).sum(1)
            incoming = post_dmix[replica, :active, :channels].double().split((copies, copies, copies * copies), -1)
            seed = (incoming[0], incoming[1], incoming[2].reshape(-1, copies, copies),
                    norm_dx[owner, :active].double(), residual_dx[replica].reshape(block, copies, hidden)[:active].double())
            expected = torch.autograd.grad((pre, post_gate, residual, collapsed, x), (x, a), seed)
            result_metrics = {}
            for name, actual, ref in (("stream", streams[:active], expected[0]),
                                       ("premix", premix[:active, :copies], expected[1])):
                delta = actual.double() - ref
                denom = float(ref.norm())
                rel = float(delta.norm()) / denom if denom else 0.
                assert (rel < .003 if denom else not torch.count_nonzero(delta)), (owner, active, layer, name, rel)
                result_metrics[name] = dict(relative_l2=rel, max_abs=float(delta.abs().max()))
            assert not torch.count_nonzero(streams[active:]) and not torch.count_nonzero(premix[active:])
            assert not torch.count_nonzero(premix[:, copies:])
            cases.append(dict(owner=owner, active_rows=active, checkpoint_layer=(36, 39)[layer],
                              tape_slot=slot, mode=mode, metrics=result_metrics,
                              **timing))
    if args.trace_log:
        from benchmark_dsv41_a3_compressed_history import trace_device

        trace_device(cases, args.trace_log, 5, args.rounds)
    print(json.dumps(dict(passed=True, block=block, tp=tp, dp=dp, checkpoint=str(args.checkpoint),
                          last_layers=last_layers, cases=cases)), flush=True)


if __name__ == "__main__":
    main()
