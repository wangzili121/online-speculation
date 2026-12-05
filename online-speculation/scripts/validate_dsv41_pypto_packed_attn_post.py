#!/usr/bin/env python3
"""Check the captured draft Attention post backward and FP32 TP broadcast."""

import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--fixture-tp", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--block", type=int, choices=(16, 32), default=32)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--synthetic-weights", action="store_true",
                        help="Use seeded mHC weights for the topology and boundary checks")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--a3", action="store_true", help="Use the native A3 serving implementation")
    parser.add_argument("--boundary-rounds", type=int, default=0,
                        help="Pair full and parameter-only boundary execution after checking the reference")
    parser.add_argument("--simulator", action="store_true")
    parser.add_argument("--last-layers", type=int, choices=(1, 2, 4), default=4)
    args = parser.parse_args()
    if args.boundary_rounds < 0 or (args.boundary_rounds and not args.a3):
        parser.error("--boundary-rounds requires --a3 and a positive sample count")
    if args.fixture_tp == 1 and not args.a3:
        parser.error("Single-rank validation requires --a3")
    devices = [int(value) for value in args.devices.split(",")]
    block, tp, world = args.block, args.fixture_tp, len(devices)
    if len(set(devices)) != world or world % tp or not any((args.checkpoint, args.synthetic_weights, args.compile_only)):
        parser.error("Use distinct devices in complete TP groups and provide the weights for execution")

    import torch
    if args.a3:
        from models.deepseek_v4_1_flash_a3.orthrus_draft.attention_tape import packed_attention_tape_shapes
        from models.deepseek_v4_1_flash_a3.orthrus_draft.online.attention_post_vjp import (
            PackedAttentionPostVJP, make_packed_attn_post_vjp,
        )
        from models.deepseek_v4_1_flash_a3.orthrus_draft.online.ffn_mhc_vjp import PackedFFNAttentionGradient
    else:
        from blockspec.dsv41_packed_attention_tape import packed_attention_tape_shapes
        from blockspec.dsv41_packed_attn_post_vjp import PackedAttentionPostVJP, make_packed_attn_post_vjp
        from blockspec.dsv41_packed_ffn_mhc_vjp import PackedFFNAttentionGradient
    from models.deepseek_v4_1_flash_a3.config import FLASH as model
    from models.deepseek_v4_1_flash_a3.hc import golden_mhc_mixes
    from models.deepseek_v4_1_flash_a3.weights import Checkpoint
    from pypto.backend import BackendType
    from pypto.ir import DistributedConfig
    from pypto.runtime import ExecutionMode, RunConfig, StackedDeviceTensor
    from pypto.runtime.distributed_runner import DistributedWorker
    from simpler_setup.log_config import configure_logging

    configure_logging("warn")
    torch.set_num_threads(4)
    dp, last_n = world // tp, args.last_layers
    hidden, copies, channels = model.hidden_size, model.hc_mult, model.mix_hc
    ranks, owners = tuple(range(world)), tuple(range(0, world, tp))
    mode = ExecutionMode.SIM if args.simulator else ExecutionMode.ONBOARD
    config = RunConfig(backend_type=BackendType.Ascend910B, execution_mode=mode,
                       distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0))
    graph = make_packed_attn_post_vjp(block, last_n, model, dp, tp).compile(config=config)
    if args.compile_only:
        print(json.dumps(dict(passed=True, compiled=True, block=block, tp=tp, dp=dp, ep=world, last_n=last_n)))
        return

    layers = (39,) if last_n == 1 else (36, 39)
    names = ("hc_attn_fn", "hc_attn_scale", "hc_attn_base")
    generator = torch.Generator().manual_seed(613909)
    if args.synthetic_weights:
        weights = dict(
            hc_attn_fn=torch.randn(len(layers), channels, copies * hidden, generator=generator) * .01,
            hc_attn_scale=torch.full((len(layers), 3), .5),
            hc_attn_base=torch.randn(len(layers), channels, generator=generator) * .05,
        )
    else:
        checkpoint = Checkpoint(args.checkpoint)
        weights = {key: torch.stack([checkpoint.tensor(f"layers.{idx}.{key}").float() for idx in layers])
                   for key in names}
    shape = packed_attention_tape_shapes(block, last_n, hidden, copies)
    tape = {key: torch.empty((dp, *dimensions), dtype=getattr(torch, dtype))
            for key, (dimensions, dtype) in shape.items()}
    tape["attention_tape_residual"].normal_(generator=generator)
    tape["attention_tape_delta"].normal_(generator=generator)
    tape["attention_tape_mixes"].zero_()
    first = len(layers) - last_n  # Fixture weights occupy the final slots of the resident tape.
    for replica in range(dp):
        for layer in range(len(layers)):
            slot = layer - first
            x = tape["attention_tape_residual"][replica].reshape(last_n, block, copies, hidden)[slot]
            _, post, combo = golden_mhc_mixes(x, *(weight[layer] for weight in weights.values()))
            ds = tape["attention_tape_mixes"][replica, slot * block:(slot + 1) * block]
            ds[:, copies:2 * copies] = post
            ds[:, 2 * copies:channels] = combo.flatten(1)
    streams = torch.randn(dp, block * copies, hidden, generator=generator) * .05
    premix = torch.randn(dp, block, 16, generator=generator) * .1
    cases = []

    with DistributedWorker([graph], config, persistent=True, reset_persistent_windows=False) as runtime:
        def upload(value, rank):
            return runtime.alloc_tensor(value.shape, value.dtype, init=value, worker_id=rank)

        def read(value, rank):
            result = torch.empty(value.shape, dtype=value.dtype)
            runtime.copy_from(result.data_ptr(), value.data_ptr, result.nbytes, worker_id=rank)
            return result

        def stack(values):
            return StackedDeviceTensor([upload(value, rank) for rank, value in zip(owners, values, strict=True)],
                                       values.shape, owners)

        rank_tapes = [{} for _ in ranks]
        banks = [{} for _ in ranks]
        for replica, owner in enumerate(owners):
            rank_tapes[owner] = {key: upload(value[replica], owner) for key, value in tape.items()}
            banks[owner] = {key: upload(value, owner) for key, value in weights.items()}
        actor_model = SimpleNamespace(num_hidden_layers=last_n + first, hc_mult=copies, hidden_size=hidden)
        proposer = SimpleNamespace(world=world, block=block, last_layers=last_n, runtime=runtime,
                                   config=config, ranks=rank_tapes)
        ffn_mhc = SimpleNamespace(owners=owners, outputs=(stack(streams), stack(premix)))
        reverse = PackedAttentionPostVJP(proposer, ffn_mhc, graph, banks, actor_model)
        tail = len(layers) - 1
        for owner, active, layer in ((owners[0], block, tail), (owners[-1], 7, 0), (owners[0], 1, tail)):
            replica, slot = owner // tp, layer - first
            student = SimpleNamespace(ffn_tape={owner: rank_tapes[owner]})
            seed = PackedFFNAttentionGradient(owner, layer, active, ffn_mhc.outputs[0].shards[replica],
                                              ffn_mhc.outputs[1].shards[replica], 0.)
            samples = [reverse(student, seed) for _ in range(7)]
            result = samples[-1]
            dx = read(result.residual, owner).reshape(block, copies, hidden)
            delta = read(result.delta.shards[owner], owner)
            for lane in range(1, tp):
                torch.testing.assert_close(read(result.delta.shards[owner + lane], owner + lane), delta, atol=0, rtol=0)

            x = tape["attention_tape_residual"][replica].reshape(last_n, block, copies, hidden)[slot, :active]
            x = x.double().requires_grad_(True)
            d = tape["attention_tape_delta"][replica, slot * block:slot * block + active]
            d = d.double().requires_grad_(True)
            fn, scale, bias = (weight[layer].double() for weight in weights.values())
            flat = x.flatten(1)
            p = torch.nn.functional.linear(flat, fn) * torch.rsqrt(flat.square().mean(-1, keepdim=True)
                                                                 + model.rms_norm_eps)
            p1, p2, p3 = p.split((copies, copies, copies * copies), dim=-1)
            b1, b2, b3 = bias.split((copies, copies, copies * copies))
            pre = torch.sigmoid(p1 * scale[0] + b1) + model.hc_eps
            post = 2 * torch.sigmoid(p2 * scale[1] + b2)
            combo = (p3 * scale[2] + b3).reshape(-1, copies, copies).softmax(-1) + model.hc_eps
            combo = combo / (combo.sum(-2, keepdim=True) + model.hc_eps)
            for _ in range(model.hc_sinkhorn_iters - 1):
                combo = combo / (combo.sum(-1, keepdim=True) + model.hc_eps)
                combo = combo / (combo.sum(-2, keepdim=True) + model.hc_eps)
            y = d[:, None] * post[:, :, None] + (combo.transpose(1, 2) @ x)
            expected = torch.autograd.grad((y, pre), (x, d),
                                            (streams[replica].reshape(block, copies, hidden)[:active].double(),
                                             premix[replica, :active, :copies].double()))
            metrics = {}
            for name, actual, ref in (("residual", dx, expected[0]), ("projection", delta, expected[1])):
                error = actual[:active].double() - ref
                relative = float(error.norm() / ref.norm())
                assert relative < 1e-5 and not torch.count_nonzero(actual[active:]), (name, owner, active, relative)
                metrics[name] = dict(relative_l2=relative, max_abs=float(error.abs().max()))
            case = dict(owner=owner, active_rows=active, checkpoint_layer=layers[layer], tape_slot=slot,
                        metrics=metrics, tp_byte_exact=True, delta_max_abs=float(delta.abs().max()))
            if not args.simulator:
                case["warm_median_ms"] = 1000 * median(step.seconds for step in samples[1:])
            if args.boundary_rounds:
                warmup = 0 if args.simulator else 5
                times = {"full": [], "boundary": []}
                names = tuple(times)
                for step in range(warmup + args.boundary_rounds):
                    for name in names if step % 2 == 0 else names[::-1]:
                        keep_input = name == "full"
                        sampled = reverse(student, seed, propagate_input=keep_input)
                        assert (sampled.residual is not None) == keep_input
                        if not args.simulator and step >= warmup:
                            times[name].append(sampled.seconds * 1000)
                        if step in (0, warmup, warmup + args.boundary_rounds - 1):
                            for rank in range(owner, owner + tp):
                                observed = read(sampled.delta.shards[rank], rank)
                                assert torch.equal(observed.view(torch.int32), delta.view(torch.int32))
                case["boundary_byte_exact"] = True
                if not args.simulator:
                    case.update(boundary_warmup=warmup, samples_ms=times)
                    case["median_ms"] = {name: median(timings) for name, timings in times.items()}
            cases.append(case)

        # Replay the observed boundary failure independently of FFN and Adam.
        incoming_max = float(streams[replica, :active * copies].abs().max())
        assert incoming_max > 0 and float(delta.abs().max()) > 0
        mixes = tape["attention_tape_mixes"][replica].clone()
        mixes[slot * block:(slot + 1) * block, copies:2 * copies].zero_()
        view = rank_tapes[owner]["attention_tape_mixes"]
        runtime.copy_to(view.data_ptr, mixes.data_ptr(), mixes.nbytes, worker_id=owner)
        missing_mix = reverse(student, seed)
        for rank in range(owner, owner + tp):
            assert not torch.count_nonzero(read(missing_mix.delta.shards[rank], rank))
        runtime.copy_to(view.data_ptr, tape["attention_tape_mixes"][replica].data_ptr(), mixes.nbytes, worker_id=owner)
        restored = reverse(student, seed)
        torch.testing.assert_close(read(restored.delta.shards[owner], owner), delta, atol=0, rtol=0)
        zero_post_mix = dict(owner=owner, incoming_max=incoming_max, projection_exactly_zero=True,
                             restored_bitwise=True)
    print(json.dumps(dict(passed=True, block=block, tp=tp, dp=dp, last_n=last_n, simulator=args.simulator,
                          native_a3=args.a3, checkpoint=str(args.checkpoint) if args.checkpoint else None,
                          synthetic_weights=args.synthetic_weights, cases=cases,
                          zero_post_mix=zero_post_mix)), flush=True)


if __name__ == "__main__":
    main()
