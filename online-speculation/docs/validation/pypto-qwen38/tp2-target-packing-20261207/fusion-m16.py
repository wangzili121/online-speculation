"""Pair both M128 halves while keeping the existing interleaved NZ weight layout."""

import pypto.language as pl


@pl.jit.inline(auto_scope=False)
def gate_up_paired_m256(x: pl.Tensor, w: pl.Tensor[[1, 17408, 5120], pl.BF16, pl.NZ],
                       out: pl.Tensor):
    with pl.spmd(pl.system.available_cluster_count(), name_hint="orthrus_m256_gate_up_swiglu"):
        for panel in pl.range(pl.tile.get_block_idx(), 136, pl.tile.get_block_num()):
            col = panel * 64
            gate_col = panel // 2 * 256 + panel % 2 * 64
            g0 = pl.create_tensor([128, 64], dtype=pl.FP32)
            u0 = pl.create_tensor([128, 64], dtype=pl.FP32)
            g1 = pl.create_tensor([128, 64], dtype=pl.FP32)
            u1 = pl.create_tensor([128, 64], dtype=pl.FP32)
            for k in pl.pipeline(0, 20, stage=2):
                gw = pl.slice(w, [1, 64, 256], [0, gate_col, k * 256], drop_dims=[0])
                uw = pl.slice(w, [1, 64, 256], [0, gate_col + 128, k * 256], drop_dims=[0])
                first = pl.slice(x, [128, 256], [0, k * 256])
                second = pl.slice(x, [128, 256], [128, k * 256])
                g0 = pl.matmul_acc(g0, first, gw, b_trans=True, init_cond=k == 0)
                u0 = pl.matmul_acc(u0, first, uw, b_trans=True, init_cond=k == 0)
                g1 = pl.matmul_acc(g1, second, gw, b_trans=True, init_cond=k == 0)
                u1 = pl.matmul_acc(u1, second, uw, b_trans=True, init_cond=k == 0)
            for part in pl.range(8):
                gate = pl.slice(g0, [16, 64], [part * 16, 0])
                up = pl.slice(u0, [16, 64], [part * 16, 0])
                for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    gate_lane = pl.aiv_shard(gate)
                    up_lane = pl.aiv_shard(up)
                    gate_bf16 = pl.cast(gate_lane, pl.BF16, mode="rint")
                    up_bf16 = pl.cast(up_lane, pl.BF16, mode="rint")
                    g = pl.cast(gate_bf16, pl.FP32)
                    u = pl.cast(up_bf16, pl.FP32)
                    e = pl.exp(pl.neg(pl.abs(g)))
                    positive = pl.cmp(g, 0.0, cmp_type=5)
                    sigmoid = pl.div(pl.sub(e, pl.mul(positive, pl.sub(e, 1.0))),
                                     pl.add(e, 1.0), high_precision=True)
                    silu = pl.cast(pl.mul(g, sigmoid), pl.BF16, mode="rint")
                    product = pl.cast(pl.mul(pl.cast(silu, pl.FP32), u), pl.BF16, mode="rint")
                    start = part * 16 + lane * 8
                    out[start:start + 8, col:col + 64] = product
            for part in pl.range(8):
                gate = pl.slice(g1, [16, 64], [part * 16, 0])
                up = pl.slice(u1, [16, 64], [part * 16, 0])
                for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    gate_lane = pl.aiv_shard(gate)
                    up_lane = pl.aiv_shard(up)
                    gate_bf16 = pl.cast(gate_lane, pl.BF16, mode="rint")
                    up_bf16 = pl.cast(up_lane, pl.BF16, mode="rint")
                    g = pl.cast(gate_bf16, pl.FP32)
                    u = pl.cast(up_bf16, pl.FP32)
                    e = pl.exp(pl.neg(pl.abs(g)))
                    positive = pl.cmp(g, 0.0, cmp_type=5)
                    sigmoid = pl.div(pl.sub(e, pl.mul(positive, pl.sub(e, 1.0))),
                                     pl.add(e, 1.0), high_precision=True)
                    silu = pl.cast(pl.mul(g, sigmoid), pl.BF16, mode="rint")
                    product = pl.cast(pl.mul(pl.cast(silu, pl.FP32), u), pl.BF16, mode="rint")
                    start = 128 + part * 16 + lane * 8
                    out[start:start + 8, col:col + 64] = product
    return out
