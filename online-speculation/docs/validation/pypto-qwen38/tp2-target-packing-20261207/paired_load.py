"""Read each interleaved gate/up panel as one SwiGLU input tile."""

import pypto.language as pl


@pl.jit.inline(auto_scope=False)
def gate_up_paired_load(x: pl.Tensor, w: pl.Tensor, out: pl.Tensor, tile: pl.constexpr):
    rows = pl.tensor.dim(x, 0)
    projected = pl.create_tensor([rows, 17408], dtype=pl.BF16)
    mat_tasks = rows // 256 * 136
    with pl.spmd(pl.system.available_cluster_count(), name_hint="qwen_prefill_gate_up_pair_rows"):
        for task in pl.range(pl.tile.get_block_idx(), mat_tasks, pl.tile.get_block_num()):
            row = task // 136 * 256
            col = task % 136 * 128
            first = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            second = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for k in pl.pipeline(0, 20, stage=2):
                weights = pl.tile.load(w, [0, col, k * 256], [1, 128, 256], target_memory=pl.Mem.Mat)
                wt = pl.tile.transpose_view(pl.tile.reshape(weights, [128, 256]))
                a = pl.tile.load(x, [row, k * 256], [128, 256], target_memory=pl.Mem.Mat)
                b = pl.tile.load(x, [row + 128, k * 256], [128, 256], target_memory=pl.Mem.Mat)
                first = pl.tile.matmul_acc(first, a, wt, init_cond=k == 0)
                second = pl.tile.matmul_acc(second, b, wt, init_cond=k == 0)
            pl.store(first, [row, col], projected)
            pl.store(second, [row + 128, col], projected)
    vec_tasks = rows // tile * 68
    with pl.spmd(64, name_hint="qwen_prefill_swiglu_pair_rows"):
        for task in pl.range(pl.tile.get_block_idx(), vec_tasks, pl.tile.get_block_num()):
            row = task // 68 * tile
            panel = task % 68
            pair = pl.tile.load(projected, [row, panel * 256], [tile, 256], target_memory=pl.Mem.Vec)
            gate = pl.cast(pl.tile.slice(pair, [tile, 128], [0, 0]), pl.FP32)
            up = pl.cast(pl.tile.slice(pair, [tile, 128], [0, 128]), pl.FP32)
            exp = pl.exp(pl.neg(pl.abs(gate)))
            positive = pl.tile.select(pl.tile.cmps(gate, 0.0, cmp_type=5),
                                      pl.tile.full([tile, 128], dtype=pl.FP32, value=1.0), 0.0)
            sigmoid = pl.div(pl.sub(exp, pl.mul(positive, pl.sub(exp, 1.0))),
                             pl.add(exp, 1.0), high_precision=True)
            silu = pl.cast(pl.mul(gate, sigmoid), pl.BF16, mode="rint")
            product = pl.cast(pl.mul(pl.cast(silu, pl.FP32), up), pl.BF16, mode="rint")
            pl.store(product, [row, panel * 128], out)
    return out
