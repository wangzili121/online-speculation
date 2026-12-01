#!/usr/bin/env python3
"""Pair the resident SWA output projection and FFN post-mix VJP with their pinned baselines."""

import argparse
from dataclasses import asdict
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from models.deepseek_v4_1_flash_a3.config import FLASH, TP_SIZE
from models.deepseek_v4_1_flash_a3.device_views import resident_graph_argument
from models.deepseek_v4_1_flash_a3.o_proj import golden_o_proj
from models.deepseek_v4_1_flash_a3.orthrus_draft.ffn_tape import make_packed_ffn_post_vjp, packed_ffn_tape_shapes
from models.deepseek_v4_1_flash_a3.orthrus_draft.projections import (
    OUTPUT_TENSORS, make_packed_draft_output_tape, pack_draft_output_projection, prepare_output,
)
from models.deepseek_v4_1_flash_a3.weights import Checkpoint, bf16_nz_shape
from pypto.backend import BackendType
from pypto.ir import DistributedConfig
from pypto.runtime import ExecutionMode, RunConfig
from pypto.runtime.distributed_runner import DistributedWorker

from benchmark_dsv41_a3_compressed_history import trace_device
from benchmark_dsv41_a3_final_vjp import read, upload
from validate_dsv41_pypto_packed_wo_training import make_capture


def load_prior(args, name):
    spec = spec_from_file_location(f"models.deepseek_v4_1_flash_a3.orthrus_draft._prior_{name}", args.baseline)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pair(runtime, config, graphs, prepare, scalars, check, warmup, rounds):
    order = tuple(graphs)
    buffers = {name: prepare(runtime) for name in order}
    cases = []
    for metadata, arguments in scalars:
        times = {name: [] for name in order}
        for step in range(warmup + rounds):
            observed = {}
            for name in order if step % 2 == 0 else order[::-1]:
                bindings, outputs = buffers[name]
                start = perf_counter_ns()
                runtime.run(graphs[name], *bindings, *arguments, config=config)
                elapsed = (perf_counter_ns() - start) / 1000
                if step >= warmup:
                    times[name].append(elapsed)
                observed[name] = [read(runtime, buffer) for buffer in outputs]
            for first, second in zip(observed["baseline"], observed["candidate"], strict=True):
                assert torch.equal(first.view(torch.uint8), second.view(torch.uint8)), metadata
        cases.append(dict(**metadata, byte_exact=True, max_abs=check(observed["candidate"], metadata),
                          samples_us=times, median_us={name: median(data) for name, data in times.items()}))
    return cases


def measure_wo(args, config):
    block, model, tp = args.block, FLASH, TP_SIZE
    prior = load_prior(args, "projections")
    graphs = {label: make_capture(block, 1, model, tp, True, projection=factory, head_major=1).compile(config=config)
              for label, factory in (("baseline", prior.make_packed_draft_output_tape),
                                     ("candidate", make_packed_draft_output_tape))}
    rng = torch.Generator().manual_seed(771943)
    heads, dim, hidden = model.num_attention_heads // tp, model.head_dim, model.hidden_size
    groups = model.o_groups // tp
    layer = 0
    checkpoint = Checkpoint(args.checkpoint)
    weights = prepare_output({key: checkpoint.tensor(f"layers.{layer}.attn.{key}") for key in OUTPUT_TENSORS},
                             asdict(model), tp_rank=0, tp=tp)
    packed = pack_draft_output_projection(weights)
    a, b = packed["wo_a"], packed["wo_b"]
    attended = torch.randn((block, heads, dim), generator=rng) * .3
    position = torch.randn((block, 1, model.qk_rope_head_dim // 2), generator=rng)
    cosine, sine = position.cos(), position.sin()
    ref = golden_o_proj(attended.bfloat16(), cosine, sine, weights["wo_a"].transpose(-1, -2), weights["wo_b"])
    def prepare(runtime):
        values = (attended.transpose(0, 1).reshape(-1, dim),
                  a.reshape(bf16_nz_shape(*a.shape)), b.reshape(bf16_nz_shape(1, *b.shape)),
                  cosine[:, 0], sine[:, 0], torch.empty(block, hidden, dtype=torch.bfloat16),
                  torch.full((2 * block, heads * dim), -7, dtype=torch.bfloat16),
                  torch.full((2 * block, groups * model.o_lora_rank), -7, dtype=torch.bfloat16))
        handles = [upload(runtime, value) for value in values]
        params = graphs["baseline"]._get_metadata()[0][:-1]
        bound = [resident_graph_argument(item.shards, (0,), p) for item, p in zip(handles, params, strict=True)]
        return bound, handles[5:]
    def check(values, metadata):
        output, rotated, latent = values
        torch.testing.assert_close(output, ref, atol=.003, rtol=1 / 128)
        assert torch.all(rotated[:block] == -7) and torch.all(latent[:block] == -7)
        if metadata["slot"] == -1:
            assert torch.all(rotated[block:] == -7) and torch.all(latent[block:] == -7)
        return float((output.float() - ref.float()).abs().max())
    with DistributedWorker(list(graphs.values()), config, persistent=True) as runtime:
        cases = pair(runtime, config, graphs, prepare, [({"slot": s}, (s,)) for s in (-1, 1)], check,
                     args.warmup, args.rounds)
    return dict(cases=cases, block=block, heads=heads, dim=dim, layer=layer, tp_weight_slice=0,
                checkpoint=args.checkpoint.name, layout="head_major")


def measure_ffn(args, config):
    block, tp, layers = args.block, TP_SIZE, 4
    width, copies = FLASH.hidden_size, FLASH.hc_mult
    prior = load_prior(args, "ffn_tape")
    graphs = {name: factory(block, layers, block, width, copies, 1, tp).compile(config=config)
              for name, factory in (("baseline", prior.make_packed_ffn_post_vjp),
                                    ("candidate", make_packed_ffn_post_vjp))}
    shapes = packed_ffn_tape_shapes(block, layers, tp, width, copies)
    rng = torch.Generator().manual_seed(82713)
    residual = torch.randn(shapes["ffn_tape_residual"][0], generator=rng)
    mixes = torch.randn(shapes["ffn_tape_mixes"][0], generator=rng)
    vectors = torch.randn(shapes["ffn_tape_vectors"][0], generator=rng).bfloat16()
    dy, dp = torch.randn((block, copies, width), generator=rng), torch.randn((block, 16), generator=rng)
    def prepare(runtime):
        inputs = [upload(runtime, value) for value in (residual, mixes, vectors, dy, dp)]
        outputs = [upload(runtime, torch.empty(s)) for s in ((block, width), (block * copies, width), (block, 32))]
        return inputs + outputs, outputs
    def check(values, metadata):
        active, slot = metadata["active"], metadata["slot"]
        start = slot * block
        x = residual.view(layers * block, copies, width)[start:start + active].double()
        c = mixes[start:start + active].double()
        h = dy[:active].double()
        offset = slot * (2 * block + block // tp) + block
        v = vectors[offset:offset + active].double()
        dot = torch.einsum("bsh,bth->bst", x, h).reshape(active, -1)
        expected = (
            torch.einsum("bth,bt->bh", h, c[:, copies:2 * copies]),
            torch.einsum("bth,bst->bsh", h, c[:, 2 * copies:copies * (2 + copies)].view(active, copies, copies)),
            torch.cat((dp[:active, :copies].double(), torch.einsum("bth,bh->bt", h, v), dot), dim=1),
        )
        got = values[0][:active], values[1].reshape(block, copies, width)[:active], values[2][:active, :copies * (2 + copies)]
        assert not values[0][active:].count_nonzero() and not values[1][active * copies:].count_nonzero()
        assert not values[2][active:].count_nonzero() and not values[2][:, copies * (2 + copies):].count_nonzero()
        for actual, ref in zip(got, expected, strict=True):
            torch.testing.assert_close(actual, ref.float(), atol=1e-4, rtol=2e-5)
        return [float((actual.double() - ref).abs().max()) for actual, ref in zip(got, expected, strict=True)]
    scalars = [(dict(active=active, slot=slot), (0, slot, active))
               for active, slot in ((block, 0), (1, 3), (min(7, block), 2))]
    with DistributedWorker(list(graphs.values()), config, persistent=True) as runtime:
        cases = pair(runtime, config, graphs, prepare, scalars, check, args.warmup, args.rounds)
    return dict(cases=cases, block=block, last_layers=layers, hidden=width, streams=copies, tp_tape_geometry=tp)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("wo", "ffn"))
    p.add_argument("--block", type=int, choices=(4, 8, 16, 32), required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trace-log", type=Path)
    args = p.parse_args()
    if args.stage == "wo" and args.checkpoint is None:
        p.error("Wo requires the W8A8 checkpoint")
    torch.set_num_threads(2)
    config = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD,
                       distributed_config=DistributedConfig(device_ids=[args.device], num_sub_workers=0))
    result = (measure_wo if args.stage == "wo" else measure_ffn)(args, config)
    if args.trace_log:
        trace_device(result["cases"], args.trace_log, args.warmup, args.rounds)
    result.update(passed=True, stage=args.stage, warmup=args.warmup, rounds=args.rounds)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(stage=args.stage, block=args.block, passed=True)))


if __name__ == "__main__":
    main()
