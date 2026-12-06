"""Candidate preserving draft BF16 gates before decay and beta parameters."""

import pypto.language as pl


@pl.jit.inline
def fused_draft_gates(x: pl.Tensor, aw: pl.Tensor, bw: pl.Tensor,
                     a_log: pl.Tensor, dt: pl.Tensor, decay: pl.Tensor, beta: pl.Tensor,
                     rows: pl.constexpr, k_tile: pl.constexpr):
    for worker in pl.spmd(rows // 16, name_hint="orth_draft_gdn_ab"):
        row = worker * 16
        a_acc = pl.tile.create([16, 32], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
        b_acc = pl.tile.create([16, 32], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
        for panel in pl.pipeline(0, 5120 // k_tile, stage=2):
            offset = panel * k_tile
            hidden = pl.load(x, [row, offset], [16, k_tile], target_memory=pl.MemorySpace.Mat)
            a_weight = pl.load(aw, [0, offset], [32, k_tile], target_memory=pl.MemorySpace.Mat)
            b_weight = pl.load(bw, [0, offset], [32, k_tile], target_memory=pl.MemorySpace.Mat)
            a_acc = pl.tile.matmul_acc(a_acc, hidden, pl.tile.transpose_view(a_weight), init_cond=panel == 0)
            b_acc = pl.tile.matmul_acc(b_acc, hidden, pl.tile.transpose_view(b_weight), init_cond=panel == 0)
        for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
            a = pl.tile.cast(pl.tile.cast(pl.aiv_shard(a_acc), pl.BF16, mode="rint"), pl.FP32)
            b = pl.tile.cast(pl.tile.cast(pl.aiv_shard(b_acc), pl.BF16, mode="rint"), pl.FP32)
            alpha = pl.load(a_log, [0, 0], [1, 32])
            bias = pl.tile.cast(pl.load(dt, [0, 0], [1, 32]), pl.FP32)
            shifted = pl.tile.col_expand_add(a, bias)
            softplus = pl.tile.add(pl.tile.maximums(shifted, 0.0),
                                  pl.tile.log(pl.tile.adds(pl.tile.exp(pl.tile.neg(pl.tile.abs(shifted))), 1.0)))
            decay_part = pl.tile.neg(pl.tile.col_expand_mul(softplus, pl.tile.exp(alpha)))
            pl.tile.store(decay_part, [row + lane * 8, 0], decay)
            inverse = pl.tile.adds(pl.tile.exp(pl.tile.neg(b)), 1.0)
            value = pl.tile.div(pl.tile.full([8, 32], dtype=pl.FP32, value=1.0), inverse, high_precision=True)
            beta_part = pl.tile.cast(pl.tile.cast(value, pl.BF16, mode="rint"), pl.FP32)
            pl.tile.store(beta_part, [row + lane * 8, 0], beta)
