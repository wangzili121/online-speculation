"""Compare rank-local greedy vocab decisions using the actual 27B head weights."""

import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import monotonic_ns

import pypto.language as pl
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from pypto.runtime.distributed_runner import _assemble_chip_callables
from safetensors import safe_open
from serving.model import packed_greedy_inline
import torch

from serving.orthrus.kernels.greedy import MAX_VALUE, MISSING, MIN_SCORE


ROWS = 64
HIDDEN = 5120
VOCAB = 124160
MODEL = Path("/data/disk/models/Qwen3.8-27B")


@pl.jit.inline(auto_scope=False)
def project_draft_greedy_m64(x: pl.Tensor, weight: pl.Tensor, valid: pl.Tensor,
                      decisions: pl.Tensor, rank: pl.Scalar[pl.INT32]):
    # Match the M64 and K512 reduction used by the unfused draft projection.
    best = pl.create_tensor([1024, 64], dtype=pl.FP32)
    ids = pl.create_tensor([1024, 64], dtype=pl.INT32)
    flags = pl.create_tensor([1024, 64], dtype=pl.FP32)
    blocks = pl.system.available_cluster_count()
    for worker in pl.spmd(blocks, name_hint="orth_draft_vocab_pair",
                          optimizations=[pl.cross_core_slot(slot_num=1)]):
        for panel in pl.range(worker, VOCAB // 128, blocks):
            column = panel * 128
            acc = pl.tile.create([64, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            for k in pl.pipeline(0, 10, stage=2):
                coeff = pl.load(weight, [column, k * 512], [128, 512], target_memory=pl.MemorySpace.Mat)
                lhs = pl.load(x, [0, k * 512], [64, 512], target_memory=pl.MemorySpace.Mat)
                acc = pl.tile.matmul_acc(acc, lhs, pl.tile.transpose_view(coeff), init_cond=k == 0)
            for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                logits = pl.tile.cast(pl.aiv_shard(acc), pl.BF16, mode="rint")
                for band in pl.range(2):
                    first = lane * 32 + band * 16
                    bits = pl.tile.slice(logits, [16, 128], [band * 16, 0])
                    dot = pl.tile.cast(bits, pl.FP32)
                    ramp = pl.tile.col_expand(pl.tile.full([16, 128], dtype=pl.INT32, value=0),
                                               pl.tile.arange(0, [1, 128], dtype=pl.INT32))
                    scratch = pl.create_tile([16, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                    is_finite = pl.tile.select(pl.tile.cmps(pl.tile.abs(dot), MAX_VALUE, cmp_type=3),
                                               pl.tile.full([16, 128], dtype=pl.FP32, value=1.0), 0.0)
                    panel_finite = pl.tile.row_min(is_finite, scratch)
                    panel_score = pl.tile.row_max(dot, scratch)
                    target = pl.tile.row_expand_add(pl.tile.full([16, 128], dtype=pl.FP32, value=0.0),
                                                   panel_score)
                    tied = pl.tile.cmp(dot, target, cmp_type=0)
                    candidate_indices = pl.tile.select(tied, pl.tile.cast(ramp, pl.FP32), 248320.0)
                    panel_token = pl.tile.cast(pl.tile.row_min(candidate_indices, scratch), pl.INT32)
                    pl.tile.store(pl.tile.reshape(panel_score, [1, 16]), [panel, first], best)
                    pl.tile.store(pl.tile.reshape(panel_token, [1, 16]), [panel, first], ids)
                    pl.tile.store(pl.tile.reshape(panel_finite, [1, 16]), [panel, first], flags)
    for pad in pl.spmd(54, name_hint="orth_vocab_candidates_pad"):
        i = pad + VOCAB // 128
        best[i:i + 1, :] = pl.full([1, 64], dtype=pl.FP32, value=MIN_SCORE)
        ids[i:i + 1, :] = pl.full([1, 64], dtype=pl.INT32, value=MISSING)
        flags[i:i + 1, :] = pl.full([1, 64], dtype=pl.FP32, value=1.)
    score_groups = pl.create_tensor([8, 64], dtype=pl.FP32)
    id_groups = pl.create_tensor([8, 64], dtype=pl.INT32)
    flag_groups = pl.create_tensor([8, 64], dtype=pl.FP32)
    # Reduce across panels before packing the rank-local decision records.
    for task in pl.spmd(16, name_hint="orth_vocab_candidate_groups"):
        group = task // 2
        start_row = task % 2 * 32
        values = pl.load(best, [group * 128, start_row], [128, 32], target_memory=pl.MemorySpace.Vec)
        tokens = pl.load(ids, [group * 128, start_row], [128, 32], target_memory=pl.MemorySpace.Vec)
        finite = pl.load(flags, [group * 128, start_row], [128, 32], target_memory=pl.MemorySpace.Vec)
        scores = pl.tile.col_max(values)
        group_maxima = pl.tile.col_expand(values, scores)
        group_matches = pl.tile.cmp(values, group_maxima, cmp_type=0)
        panel_indices = pl.tile.reshape(pl.tile.arange(0, [1, 128], dtype=pl.INT32), [128, 1])
        group_tokens = pl.tile.row_expand_add(tokens, pl.tile.mul(panel_indices, 128))
        winners = pl.tile.col_min(pl.tile.select(group_matches, pl.cast(group_tokens, pl.FP32), 248320.0))
        pl.tile.store(scores, [group, start_row], score_groups)
        pl.tile.store(pl.cast(winners, pl.INT32), [group, start_row], id_groups)
        pl.tile.store(pl.tile.col_min(finite), [group, start_row], flag_groups)
    for worker in pl.spmd(64, name_hint="orth_vocab_pack_greedy"):
        for row in pl.range(worker, 64, 64):
            record = pl.full([1, 16], dtype=pl.FP32, value=0.)
            pl.write(record, [0, 0], pl.cast(-1., pl.FP32))
            if pl.read(valid, [row]) != 0:
                score = pl.cast(MIN_SCORE, pl.FP32)
                token = pl.cast(MISSING, pl.INT32)
                bad = pl.cast(0, pl.INT32)
                for group in pl.range(8):
                    new_score = pl.read(score_groups, [group, row])
                    local_token = pl.read(id_groups, [group, row])
                    new_token = pl.cast(MISSING, pl.INT32)
                    if local_token < 16384:
                        new_token = pl.cast(group * 16384, pl.INT32) + local_token
                    if pl.read(flag_groups, [group, row]) != 1.0:
                        bad = pl.cast(1, pl.INT32)
                    if new_score > score:
                        score = new_score
                        token = new_token
                    elif new_score == score:
                        token = pl.min(token, new_token)
                pl.write(record, [0, 2], pl.cast(2., pl.FP32))
                if bad == 0:
                    if token < MISSING:
                        global_token = pl.cast(token + rank * VOCAB, pl.INT32)
                        pl.write(record, [0, 0], pl.cast(global_token, pl.FP32))
                        # Use the winning panel's score to preserve signed zero.
                        pl.write(record, [0, 1], pl.read(best, [token // 128, row]))
                        pl.write(record, [0, 2], pl.cast(1., pl.FP32))
            decisions[row:row + 1, :] = record


def program(fused):
    @pl.jit(auto_scope=False)
    def chip(x: pl.Tensor[[ROWS, HIDDEN], pl.BF16],
             weights: pl.Tensor[[VOCAB, HIDDEN], pl.BF16],
             valid: pl.Tensor[[ROWS], pl.INT32],
             logits: pl.InOut[pl.Tensor[[ROWS, VOCAB], pl.BF16]],
             decisions: pl.Out[pl.Tensor[[ROWS, 16], pl.FP32]],
             rank: pl.Scalar[pl.INT32]):
        if fused:
            project_draft_greedy_m64(x, weights, valid, decisions, rank)
        else:
            with pl.spmd(64, name_hint="orthrus_wide_projection_prefetch"):
                for panel in pl.range(pl.tile.get_block_idx(), VOCAB // 128, 64):
                    col = panel * 128
                    acc = pl.create_tensor([ROWS, 128], dtype=pl.FP32)
                    for k in pl.pipeline(0, HIDDEN // 512, stage=2):
                        activation = pl.slice(x, [ROWS, 512], [0, k * 512])
                        coefficients = pl.slice(weights, [128, 512], [col, k * 512])
                        acc = pl.matmul_acc(acc, activation, coefficients, b_trans=True, init_cond=k == 0)
                    logits[:ROWS, col:col + 128] = pl.cast(acc, pl.BF16, mode="rint")
            packed_greedy_inline(logits, valid, decisions, rank, 1, 0)
        return logits, decisions

    @pl.jit.host
    def forward(x: pl.Tensor[[ROWS, HIDDEN], pl.BF16],
                weights: pl.Tensor[[VOCAB, HIDDEN], pl.BF16],
                valid: pl.Tensor[[ROWS], pl.INT32],
                logits: pl.InOut[pl.Tensor[[ROWS, VOCAB], pl.BF16]],
                decisions: pl.Out[pl.Tensor[[ROWS, 16], pl.FP32]],
                rank: pl.Scalar[pl.INT32]):
        return chip(x, weights, valid, logits, decisions, rank, device=0)
    return forward


def main():
    torch.set_num_threads(2)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    specs = (((ROWS, HIDDEN), torch.bfloat16), ((VOCAB, HIDDEN), torch.bfloat16),
             ((ROWS,), torch.int32), ((ROWS, VOCAB), torch.bfloat16), ((ROWS, 16), torch.float32))
    meta = [torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in specs]
    compiled = {}
    errors = {}
    for name in ("separate", "fused"):
        try:
            kernel = program(name == "fused").compile(*meta, 0, config=config)
            _assemble_chip_callables(kernel)
            compiled[name] = kernel
        except Exception as error:
            errors[name] = str(error)
            print(name, type(error).__name__, error, flush=True)
            raise
    if "--compile-only" in sys.argv:
        return
    mapping_file = MODEL / "model.safetensors.index.json"
    mapping = json.loads(mapping_file.read_text())["weight_map"]
    name = "lm_head.weight"
    config_sha256 = hashlib.sha256((MODEL / "config.json").read_bytes()).hexdigest()
    index_sha256 = hashlib.sha256(mapping_file.read_bytes()).hexdigest()
    result = {"device": os.environ["ASCEND_RT_VISIBLE_DEVICES"], "config": config_sha256,
              "index": index_sha256, "source": "cf70230-m64-k16",
              "rows": ROWS, "hidden": HIDDEN, "vocabulary_per_rank": VOCAB, "cases": [], "errors": errors}
    rng = torch.Generator().manual_seed(5447)
    x = (torch.randn((ROWS, HIDDEN), generator=rng) * 0.125).bfloat16()
    x[0].zero_()
    x[32].zero_()
    x[-1, 0] = torch.nan
    x[-2, 1] = torch.inf
    host = torch.empty((ROWS, 16), dtype=torch.float32).share_memory_()
    with DistributedWorker(list(compiled.values()), config=config, persistent=True,
                           inherited_host_tensors=[host]) as worker:
        inputs = worker.alloc_tensor(x.shape,x.dtype,init=x)
        mask = worker.alloc_tensor((ROWS,),torch.int32)
        logits = worker.alloc_tensor((ROWS,VOCAB),torch.bfloat16)
        decisions = worker.alloc_tensor(host.shape,host.dtype)
        for rank in (0, 1):
            with safe_open(str(MODEL / mapping[name]), framework="pt", device="cpu") as shard:
                weight = shard.get_slice(name)[rank * VOCAB:(rank + 1) * VOCAB]
                resident = worker.alloc_tensor(weight.shape, weight.dtype, init=weight)
            for pattern in ("full", "draft block"):
                valid = (torch.ones(ROWS, dtype=torch.int32) if pattern == "full"
                         else ((torch.arange(ROWS) % 16 != 0) & (torch.arange(ROWS) < 61)).int())
                worker.copy_to(mask.data_ptr, valid.data_ptr(), valid.nbytes)
                records, samples = {}, {key: [] for key in compiled}
                for trial in range(13):
                    arms = list(compiled.items())
                    for key, kernel in arms if trial % 2 else arms[::-1]:
                        begin = monotonic_ns()
                        worker.run(kernel, inputs, resident, mask, logits, decisions, rank, config=config)
                        if trial >= 3:
                            samples[key].append((monotonic_ns() - begin) / 1e6)
                        if trial == 12:
                            worker.copy_from(host.data_ptr(), decisions.data_ptr, host.nbytes)
                            records[key] = host.view(torch.int32).clone()
                row_flags = records["separate"].view(torch.float32)[:,2]
                assert row_flags[32] == (1.0 if pattern == "full" else 0.0), row_flags
                tie = records["separate"].view(torch.float32)[0,:3].tolist()
                assert tie == ([float(VOCAB * rank), 0.0, 1.0] if pattern == "full" else [-1.0,0.0,0.0]), tie
                assert (row_flags[-2:] == (2.0 if pattern == "full" else 0.0)).all(), row_flags[-2:]
                different = (records["separate"] != records["fused"]).any(1).nonzero().flatten().tolist()
                r = {"rank": rank, "mask": pattern, "valid": int(valid.sum()), "different": different,
                     "median_wall_ms": {key: median(times) for key,times in samples.items()},
                     "wall_ms": samples}
                print({k:v for k,v in r.items() if k != "wall_ms"}, flush=True)
                result["cases"].append(r)
            worker.free_tensor(resident)
        for tensor in (inputs,mask,logits,decisions):
            worker.free_tensor(tensor)
    Path("draft-vocab-m64.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
