#!/usr/bin/env python3
"""Check the cloud Draft FFN boundary through repeated native TP4 rows."""

import argparse
import json
from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from models.deepseek_v4_1_flash_a3 import config as C
from models.deepseek_v4_1_flash_a3.hc import hc_ffn_decode_mixes, hc_head
from models.deepseek_v4_1_flash_a3.moe import _decode_ffn_owner_norm
from models.deepseek_v4_1_flash_a3.o_proj import retire_prefill_signals
from models.deepseek_v4_1_flash_a3.orthrus_draft.attention_tape import make_packed_attention_post_capture
from models.deepseek_v4_1_flash_a3.orthrus_draft.ffn_tape import make_packed_ffn_capture
from models.deepseek_v4_1_flash_a3.weights import Checkpoint
from pypto.backend import BackendType
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, ExecutionMode, RunConfig, StackedDeviceTensor

BLOCK, TP = 16, C.TP_SIZE
HIDDEN, COPIES = C.FLASH.hidden_size, C.FLASH.hc_mult
MIX_WIDTH = COPIES * (2 + COPIES)
LAYERS, TOPK = C.FLASH.num_hidden_layers, C.FLASH.num_experts_per_tok
LOCAL = BLOCK // TP
LAYER_VECTOR_ROWS = 2 * BLOCK + LOCAL


def make_program(last_layers):
    vector_rows = last_layers * LAYER_VECTOR_ROWS
    post = make_packed_attention_post_capture(BLOCK, 1, C.FLASH, TP)
    save = make_packed_ffn_capture(BLOCK, last_layers, TP, HIDDEN, COPIES, TOPK)

    @pl.jit(auto_scope=False)
    def shard(
        residual: pl.Tensor[[BLOCK, COPIES, HIDDEN], pl.FP32],
        incoming: pl.Tensor[[BLOCK, COPIES], pl.FP32],
        contribution: pl.Tensor[[BLOCK, HIDDEN], pl.BF16],
        fn: pl.Tensor[[MIX_WIDTH, COPIES * HIDDEN], pl.FP32],
        scale: pl.Tensor[[3], pl.FP32], bias: pl.Tensor[[MIX_WIDTH], pl.FP32],
        ffn_fn: pl.Tensor[[MIX_WIDTH, COPIES * HIDDEN], pl.FP32],
        ffn_scale: pl.Tensor[[3], pl.FP32], ffn_bias: pl.Tensor[[MIX_WIDTH], pl.FP32],
        gamma: pl.Tensor[[HIDDEN], pl.BF16],
        routes: pl.Tensor[[BLOCK, TOPK], pl.INT32], weights: pl.Tensor[[BLOCK, TOPK], pl.FP32],
        saved_residual: pl.Out[pl.Tensor[[last_layers * BLOCK * COPIES, HIDDEN], pl.FP32]],
        saved_mixes: pl.Out[pl.Tensor[[last_layers * BLOCK, 32], pl.FP32]],
        vectors: pl.InOut[pl.Tensor[[vector_rows, HIDDEN], pl.BF16]],
        ids: pl.Out[pl.Tensor[[last_layers * LOCAL, 16], pl.INT32]],
        values: pl.Out[pl.Tensor[[last_layers * LOCAL, 16], pl.FP32]],
        done: pl.InOut[pl.Tensor[[BLOCK, COPIES, HIDDEN], pl.FP32]],
        attn_delta: pl.Out[pl.Tensor[[BLOCK, HIDDEN], pl.BF16]],
        window: pld.DistributedTensor[[BLOCK, HIDDEN], pl.BF16],
        arrived: pld.DistributedTensor[[TP, 1], pl.INT32],
        rank: pl.Scalar[pl.INT32],
    ):
        attn_residual = pl.create_tensor([BLOCK * COPIES, HIDDEN], dtype=pl.FP32)
        attn_mixes = pl.create_tensor([BLOCK, 32], dtype=pl.FP32)
        for layer in pl.range(LAYERS):
            with pl.scope():
                hidden = pl.create_tensor([BLOCK, COPIES, HIDDEN], dtype=pl.FP32)
                premix = pl.create_tensor([BLOCK, COPIES], dtype=pl.FP32)
                collapsed = pl.create_tensor([BLOCK, HIDDEN], dtype=pl.BF16)
                slot = pl.cast(layer, pl.INT32) - (LAYERS - last_layers)
                post(
                    residual, incoming, contribution, fn, scale, bias, window, arrived, rank,
                    pl.cast(layer, pl.INT32) + 1, hidden, premix, collapsed,
                    attn_residual, attn_mixes, attn_delta, rank, pl.cast(layer, pl.INT32) - (LAYERS - 1),
                )
                next_pre = pl.create_tensor([BLOCK, COPIES], dtype=pl.FP32)
                ffn_post = pl.create_tensor([BLOCK, COPIES], dtype=pl.FP32)
                ffn_residual = pl.create_tensor([BLOCK, COPIES, COPIES], dtype=pl.FP32)
                hc_ffn_decode_mixes(hidden, ffn_fn, ffn_scale, ffn_bias, next_pre, ffn_post,
                                    ffn_residual, one_token=False)
                normed = pl.create_tensor([BLOCK, HIDDEN], dtype=pl.BF16)
                ffn_input: pl.Tensor[[BLOCK, HIDDEN], pl.BF16] = collapsed
                if slot >= 0:
                    ffn_input = pl.slice(vectors, [BLOCK, HIDDEN], [slot * LAYER_VECTOR_ROWS, 0])
                    hc_head(hidden, premix, ffn_input)
                _decode_ffn_owner_norm(ffn_input, gamma, normed, BLOCK, rank, LOCAL)
                if slot >= 0:
                    save(hidden, premix, ffn_post, ffn_residual, contribution,
                         normed, routes, weights, saved_residual, saved_mixes, vectors, ids, values, slot)
                    flattened = pl.reshape(done, [BLOCK * COPIES, HIDDEN])
                    source = pl.reshape(hidden, [BLOCK * COPIES, HIDDEN])
                    with pl.spmd(BLOCK, name_hint="ffn_probe_completion_anchor"):
                        row = pl.tile.get_block_idx()
                        for stream in pl.range(COPIES):
                            lane_row = row * COPIES + stream
                            pl.store(pl.load(source, [lane_row, 0], [1, HIDDEN]), [lane_row, 0], flattened)
        retire_prefill_signals(done, arrived, 0, rank)

    @pl.jit.host
    def run(
        residual: pl.Tensor[[TP, BLOCK, COPIES, HIDDEN], pl.FP32],
        incoming: pl.Tensor[[TP, BLOCK, COPIES], pl.FP32],
        contribution: pl.Tensor[[TP, BLOCK, HIDDEN], pl.BF16],
        fn: pl.Tensor[[TP, MIX_WIDTH, COPIES * HIDDEN], pl.FP32],
        scale: pl.Tensor[[TP, 3], pl.FP32], bias: pl.Tensor[[TP, MIX_WIDTH], pl.FP32],
        ffn_fn: pl.Tensor[[TP, MIX_WIDTH, COPIES * HIDDEN], pl.FP32],
        ffn_scale: pl.Tensor[[TP, 3], pl.FP32], ffn_bias: pl.Tensor[[TP, MIX_WIDTH], pl.FP32],
        gamma: pl.Tensor[[TP, HIDDEN], pl.BF16],
        routes: pl.Tensor[[TP, BLOCK, TOPK], pl.INT32], weights: pl.Tensor[[TP, BLOCK, TOPK], pl.FP32],
        saved_residual: pl.Out[pl.Tensor[[TP, last_layers * BLOCK * COPIES, HIDDEN], pl.FP32]],
        saved_mixes: pl.Out[pl.Tensor[[TP, last_layers * BLOCK, 32], pl.FP32]],
        vectors: pl.InOut[pl.Tensor[[TP, vector_rows, HIDDEN], pl.BF16]],
        ids: pl.Out[pl.Tensor[[TP, last_layers * LOCAL, 16], pl.INT32]],
        values: pl.Out[pl.Tensor[[TP, last_layers * LOCAL, 16], pl.FP32]],
        done: pl.InOut[pl.Tensor[[TP, BLOCK, COPIES, HIDDEN], pl.FP32]],
        attn_delta: pl.Out[pl.Tensor[[TP, BLOCK, HIDDEN], pl.BF16]],
    ):
        storage = pld.alloc_window_buffer([BLOCK, HIDDEN], dtype=pl.BF16)
        signals = pld.alloc_window_buffer([TP, 1], dtype=pl.INT32)
        for rank in pl.range(TP):
            shard(
                residual[rank], incoming[rank], contribution[rank], fn[rank], scale[rank],
                bias[rank], ffn_fn[rank], ffn_scale[rank], ffn_bias[rank],
                gamma[rank], routes[rank], weights[rank], saved_residual[rank],
                saved_mixes[rank], vectors[rank], ids[rank], values[rank], done[rank], attn_delta[rank],
                pld.window(storage, [BLOCK, HIDDEN], dtype=pl.BF16),
                pld.window(signals, [TP, 1], dtype=pl.INT32), pl.cast(rank, pl.INT32), device=rank,
            )

    return run


def exercise(program, config, checkpoint, rounds, last_layers):
    checkpoint = Checkpoint(checkpoint)
    rng = torch.Generator().manual_seed(592923)
    residual = torch.randn((TP, BLOCK, COPIES, HIDDEN), generator=rng) * 0.045
    incoming = torch.rand((TP, BLOCK, COPIES), generator=rng)
    contribution = (torch.randn((TP, BLOCK, HIDDEN), generator=rng) * 0.03).bfloat16()
    expected_delta = torch.zeros_like(contribution[0], dtype=torch.float32)
    for partial in contribution:
        expected_delta.add_(partial.float())
    expected_delta = expected_delta.bfloat16()

    def replicate(value):
        return value.expand(TP, *value.shape).contiguous()

    tensors = [replicate(checkpoint.tensor("layers.39." + name).float())
               for phase in ("attn", "ffn") for name in
               (f"hc_{phase}_fn", f"hc_{phase}_scale", f"hc_{phase}_base")]
    gamma = checkpoint.tensor("layers.39.ffn_norm.weight").bfloat16()
    routes = torch.randint(0, C.FLASH.n_routed_experts, (TP, BLOCK, TOPK), dtype=torch.int32, generator=rng)
    weights = torch.rand((TP, BLOCK, TOPK), generator=rng)
    outputs = [
        torch.empty((last_layers * BLOCK * COPIES, HIDDEN)),
        torch.empty((last_layers * BLOCK, 32)),
        torch.full((last_layers * LAYER_VECTOR_ROWS, HIDDEN), float("nan"), dtype=torch.bfloat16),
        torch.empty((last_layers * LOCAL, 16), dtype=torch.int32),
        torch.empty((last_layers * LOCAL, 16)),
        torch.zeros((BLOCK, COPIES, HIDDEN)),
        torch.empty((BLOCK, HIDDEN), dtype=torch.bfloat16),
    ]
    logical_ranks = tuple(range(TP))
    with DistributedWorker([program], config, persistent=True, reset_persistent_windows=False) as worker:
        def stack(values):
            tensors = [worker.alloc_tensor(value.shape, value.dtype, init=value, worker_id=rank)
                       for rank, value in zip(logical_ranks, values, strict=True)]
            return StackedDeviceTensor(tensors, values.shape, logical_ranks)

        def download(bank, rank):
            source = bank.shards[rank]
            target = torch.empty(source.shape, dtype=source.dtype)
            worker.copy_from(target.data_ptr(), source.data_ptr, target.nbytes, worker_id=rank)
            return target

        args = [stack(value) for value in (residual, incoming, contribution, *tensors, replicate(gamma), routes, weights)]
        banks = [stack(replicate(value)) for value in outputs]
        for iteration in range(rounds):
            for rank in logical_ranks:
                blank = outputs[2]
                tape = banks[2].shards[rank]
                worker.copy_to(tape.data_ptr, blank.data_ptr(), blank.nbytes, worker_id=rank)
            worker.run(program, *args, *banks, config=config)
            for rank in logical_ranks:
                torch.testing.assert_close(download(banks[-1], rank), expected_delta, atol=0, rtol=0)
                streams, mixes, vectors = [download(bank, rank) for bank in banks[:3]]
                assert vectors.isfinite().all(), (iteration, rank, "saved FFN nonfinite")
                streams = streams.reshape(last_layers, BLOCK, COPIES, HIDDEN)
                mixes = mixes.reshape(last_layers, BLOCK, 32)
                vectors = vectors.reshape(last_layers, LAYER_VECTOR_ROWS, HIDDEN)
                weighted = streams * mixes[:, :, :COPIES, None]
                expected = ((weighted[:, :, 0] + weighted[:, :, 1]) +
                            (weighted[:, :, 2] + weighted[:, :, 3])).bfloat16()
                torch.testing.assert_close(vectors[:, :BLOCK], expected, atol=0, rtol=0)
                consumed = expected[:, rank::TP].float()
                normal = consumed * torch.rsqrt(consumed.square().mean(-1, keepdim=True) + C.FLASH.rms_norm_eps)
                torch.testing.assert_close(vectors[:, 2 * BLOCK:].float(), (normal * gamma).bfloat16().float(),
                                           atol=1e-5, rtol=1 / 128)
    return rounds * TP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--last-layers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--simulate", action="store_true", help="Use the matching Simpler a2a3sim build")
    parser.add_argument("--rounds", default=8, type=int)
    args = parser.parse_args()
    if args.rounds < 1 or (not args.compile_only and args.checkpoint is None):
        parser.error("Pass a positive round count and a W8A8 checkpoint for execution")
    mode = ExecutionMode.SIM if args.simulate else ExecutionMode.ONBOARD
    config = RunConfig(backend_type=BackendType.Ascend910B, execution_mode=mode,
                       distributed_config=DistributedConfig(device_ids=list(range(TP)), num_sub_workers=0))
    program = make_program(args.last_layers).compile(config=config)
    checked = 0 if args.compile_only else exercise(
        program, config, args.checkpoint, args.rounds, args.last_layers,
    )
    print(json.dumps(dict(passed=True, compiled=True, executed=not args.compile_only, last_layers=args.last_layers,
                          block=BLOCK, execution_mode=mode.name, ranks=TP,
                          layer_scopes=LAYERS, checked_rank_rounds=checked)), flush=True)


if __name__ == "__main__":
    main()
