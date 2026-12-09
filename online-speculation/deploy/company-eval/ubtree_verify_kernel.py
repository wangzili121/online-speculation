"""Shared-prefix TP2 target forward used by the single-request DDTree benchmark."""

import pypto.language as pl
import pypto.language.distributed as pld
from serving.model import (
    POOL, TABLE, attention_output_decode_band, delta_ab_prefill_tiles, delta_gate,
    delta_normalize, embed, ffn_gate_up_nz_m16, ffn_gate_up_nz_m32, linear_bf16_qz_decode_fixpipe, linear_qkv_decode_band,
    gqa_decode_pack, gqa_paged_workers, mlp_down_decode_band, prepare_heads, residual_add_rms_norm,
    rms_norm, tp_finish, tp_sum_with_epilogue,
)
from serving.orthrus.kernels.greedy import project_greedy_decisions
from ubtree_attention import pack_tree_decode, save_tree_nodes


@pl.jit.inline
def tree_convolution(
    projected: pl.Tensor, weight: pl.Tensor, parents: pl.Tensor, count: pl.Scalar[pl.INT32],
    states: pl.Tensor, out: pl.Tensor, layer: pl.Scalar[pl.INT32],
):
    state = pl.reshape(states, [32 * 48 * 4, 5120])
    with pl.spmd(20, name_hint="tree_conv"):
        col = pl.tile.get_block_idx() * 256
        w0 = pl.cast(pl.load(weight, [0, col], [1, 256], target_memory=pl.MemorySpace.Vec), pl.FP32)
        w1 = pl.cast(pl.load(weight, [1, col], [1, 256], target_memory=pl.MemorySpace.Vec), pl.FP32)
        w2 = pl.cast(pl.load(weight, [2, col], [1, 256], target_memory=pl.MemorySpace.Vec), pl.FP32)
        w3 = pl.cast(pl.load(weight, [3, col], [1, 256], target_memory=pl.MemorySpace.Vec), pl.FP32)
        for node in pl.range(count):
            source = (pl.read(parents, [node]) * 48 + layer) * 4
            old = pl.load(state, [source, col], [4, 256], target_memory=pl.MemorySpace.Vec)
            current = pl.load(projected, [node, col], [1, 256], target_memory=pl.MemorySpace.Vec)
            x1 = pl.tile.slice(old, [1, 256], [1, 0])
            x2 = pl.tile.slice(old, [1, 256], [2, 0])
            x3 = pl.tile.slice(old, [1, 256], [3, 0])
            left = pl.add(pl.mul(pl.cast(x1, pl.FP32), w0), pl.mul(pl.cast(x2, pl.FP32), w1))
            right = pl.add(pl.mul(pl.cast(x3, pl.FP32), w2), pl.mul(pl.cast(current, pl.FP32), w3))
            conv = pl.cast(pl.cast(pl.add(left, right), pl.BF16, mode="rint"), pl.FP32)
            e = pl.exp(pl.neg(pl.abs(conv)))
            positive = pl.tile.select(pl.tile.cmps(conv, 0.0, cmp_type=5),
                                      pl.tile.full([1, 256], dtype=pl.FP32, value=1.0), 0.0)
            sig = pl.div(pl.sub(e, pl.mul(positive, pl.sub(e, 1.0))), pl.add(e, 1.0), high_precision=True)
            pl.store(pl.cast(pl.mul(conv, sig), pl.BF16, mode="rint"), [node, col], out)
            dest = (node * 48 + layer) * 4
            next_state = pl.tile.full([4, 256], dtype=pl.BF16, value=0.0)
            next_state = pl.tile.assemble(next_state, pl.tile.slice(old, [3, 256], [1, 0]), [0, 0])
            next_state = pl.tile.assemble(next_state, current, [3, 0])
            pl.store(next_state, [dest, col], state)
    return out, states


@pl.jit.inline
def tree_delta(
    conv: pl.Tensor, qn: pl.Tensor, kn: pl.Tensor, gates: pl.Tensor, betas: pl.Tensor,
    parents: pl.Tensor, count: pl.Scalar[pl.INT32], states: pl.Tensor, out: pl.Tensor,
    layer: pl.Scalar[pl.INT32],
):
    state = pl.reshape(states, [32 * 48 * 3072, 128])
    with pl.spmd(48, name_hint="tree_delta"):
        task = pl.tile.get_block_idx()
        head = task // 2
        value_col = task % 2 * 64
        qk_col = head // 3 * 128
        scratch = pl.create_tile([64, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
        root = layer * 3072 + head * 128 + value_col
        previous = pl.load(state, [root, 0], [64, 128], target_memory=pl.MemorySpace.Vec)
        for node in pl.range(count):
            parent = pl.read(parents, [node])
            if node > 0:
                if parent != node - 1:
                    source = (parent * 48 + layer) * 3072 + head * 128 + value_col
                    previous = pl.load(state, [source, 0], [64, 128], target_memory=pl.MemorySpace.Vec)
            query = pl.load(qn, [node, qk_col], [1, 128], target_memory=pl.MemorySpace.Vec)
            key = pl.load(kn, [node, qk_col], [1, 128], target_memory=pl.MemorySpace.Vec)
            value = pl.cast(pl.load(conv, [node, 2048 + head * 128 + value_col],
                                    [1, 64], target_memory=pl.MemorySpace.Vec), pl.FP32)
            gate = pl.read(gates, [node, head])
            beta = pl.read(betas, [node, head])
            decay = pl.exp(pl.mul(pl.tile.full([1, 128], dtype=pl.FP32, value=1.0), gate))
            decayed = pl.col_expand_mul(previous, decay)
            memory = pl.row_sum(pl.col_expand_mul(decayed, key), scratch)
            correction = pl.mul(pl.sub(pl.tile.reshape(value, [64, 1]), memory), beta)
            update = pl.row_expand_mul(pl.tile.full([64, 128], dtype=pl.FP32, value=1.0), correction)
            state_after = pl.add(decayed, pl.col_expand_mul(update, key))
            result = pl.tile.reshape(pl.row_sum(pl.col_expand_mul(state_after, query), scratch), [1, 64])
            pl.store(pl.cast(result, pl.BF16, mode="rint"), [node, head * 128 + value_col], out)
            dest = (node * 48 + layer) * 3072 + head * 128 + value_col
            pl.store(state_after, [dest, 0], state)
            previous = state_after
    return out, states


@pl.jit.inline
def materialize_tree_tails(
    k: pl.Tensor, qkv: pl.Tensor, ancestors: pl.Tensor, jobs: pl.Tensor,
    key_pool: pl.Tensor, value_pool: pl.Tensor, tail_count: pl.Scalar[pl.INT32],
    anchor: pl.Scalar[pl.INT32], source_page: pl.Scalar[pl.INT32], layer: pl.Scalar[pl.INT32],
):
    # Each job owns one physical page. Nodes on a path use their own causal
    # length when they read that page, even if it contains deeper candidates.
    pool = pl.tensor.dim(key_pool, 2)
    rows = 34 * pool * 128
    keys = pl.reshape(key_pool, [rows, 256])
    values = pl.reshape(value_pool, [rows, 256])
    with pl.spmd(64, name_hint="tree_attention_tails"):
        for task in pl.range(pl.tile.get_block_idx(), tail_count * 2, 64):
            job = task // 2
            head = task % 2
            base = (layer * 2 + head) * pool
            page = pl.read(jobs, [job, 0])
            node = pl.read(jobs, [job, 1])
            logical = pl.read(jobs, [job, 2])
            end = pl.read(jobs, [job, 3])
            dest = (base + page) * 128
            if logical == anchor // 128:
                partial = anchor % 128
                source = (base + source_page) * 128
                for offset in pl.range(0, partial, 16):
                    valid = pl.min(partial - offset, 16)
                    cached_key = pl.load(keys, [source + offset, 0], [16, 256],
                                         valid_shape=[valid, 256], target_memory=pl.MemorySpace.Vec)
                    cached_value = pl.load(values, [source + offset, 0], [16, 256],
                                           valid_shape=[valid, 256], target_memory=pl.MemorySpace.Vec)
                    pl.store(cached_key, [dest + offset, 0], keys)
                    pl.store(cached_value, [dest + offset, 0], values)
            for pos in pl.range(pl.max(anchor, logical * 128), end):
                row = pl.read(ancestors, [node, pos - anchor])
                dst = dest + pos % 128
                key = pl.load(k, [row, head * 256], [1, 256], target_memory=pl.MemorySpace.Vec)
                value = pl.load(qkv, [row, 6656 + head * 256], [1, 256], target_memory=pl.MemorySpace.Vec)
                pl.store(key, [dst, 0], keys)
                pl.store(value, [dst, 0], values)
    return key_pool, value_pool

@pl.jit(auto_scope=False)
def tree_model(
    ids: pl.Tensor[[32], pl.INT32],
    embedding: pl.Tensor[[248320, 5120], pl.BF16],
    final_gamma: pl.Tensor[[1, 5120], pl.FP32],
    lm_head: pl.Tensor[[124160, 5120], pl.BF16],
    input_gamma: pl.Tensor[[64, 5120], pl.FP32],
    post_gamma: pl.Tensor[[64, 5120], pl.FP32],
    gate_up: pl.Tensor[[64, 17408, 5120], pl.BF16, pl.NZ],
    down: pl.Tensor[[327680, 8704], pl.BF16],
    delta_qkv: pl.Tensor[[245760, 5120], pl.BF16],
    delta_z: pl.Tensor[[147456, 5120], pl.BF16],
    delta_out: pl.Tensor[[245760, 3072], pl.BF16],
    delta_a: pl.Tensor[[6144, 5120], pl.BF16],
    delta_b: pl.Tensor[[6144, 5120], pl.BF16],
    delta_conv: pl.Tensor[[192, 5120], pl.BF16],
    delta_a_log: pl.Tensor[[48, 32], pl.BF16],
    delta_dt: pl.Tensor[[48, 32], pl.BF16],
    delta_norm: pl.Tensor[[48, 128], pl.BF16],
    full_qkv: pl.Tensor[[114688, 5120], pl.BF16],
    full_q_gamma: pl.Tensor[[16, 256], pl.FP32],
    full_k_gamma: pl.Tensor[[16, 256], pl.FP32],
    full_out: pl.Tensor[[81920, 3072], pl.BF16],
    counts: pl.Tensor[[32], pl.INT32], rows: pl.Tensor[[32], pl.INT32],
    positions: pl.Tensor[[32], pl.INT32], slots: pl.Tensor[[32], pl.INT32],
    parents: pl.Tensor[[32], pl.INT32], ancestors: pl.Tensor[[32, 16], pl.INT32],
    cos: pl.Tensor[[32, 64], pl.BF16], sin: pl.Tensor[[32, 64], pl.BF16],
    tail_jobs: pl.Tensor[[64, 8], pl.INT32], tables: pl.Tensor[[32, TABLE], pl.INT32],
    conv: pl.InOut[pl.Tensor[[32, 48, 4, 5120], pl.BF16]],
    recurrent: pl.InOut[pl.Tensor[[32, 48, 24, 128, 128], pl.FP32]],
    keys: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    values: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    decisions: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
    window: pld.DistributedTensor[[16384, 5120], pl.FP32],
    signals: pld.DistributedTensor[[2, 1], pl.INT32],
    rank: pl.Scalar[pl.INT32], count: pl.Scalar[pl.INT32],
    anchor: pl.Scalar[pl.INT32], source_page: pl.Scalar[pl.INT32], tail_count: pl.Scalar[pl.INT32],
    scratch_page: pl.Scalar[pl.INT32], physical_rows: pl.constexpr, tp_width: pl.constexpr,
):
    with pl.scope():
        hidden = pl.create_tensor([physical_rows, 5120], dtype=pl.BF16)
        norm = pl.create_tensor([physical_rows, 5120], dtype=pl.BF16)
        partial = pl.create_tensor([physical_rows, 5120], dtype=pl.FP32)
        attention = pl.create_tensor([physical_rows, 5120], dtype=pl.BF16)
        residual = pl.create_tensor([physical_rows, 5120], dtype=pl.BF16)
        middle = pl.create_tensor([physical_rows, 8704], dtype=pl.BF16)
        projected = pl.create_tensor([physical_rows, 5120], dtype=pl.BF16)
        convolved = pl.create_tensor([physical_rows, 5120], dtype=pl.BF16)
        z = pl.create_tensor([physical_rows, 3072], dtype=pl.BF16)
        qn = pl.create_tensor([physical_rows, 1024], dtype=pl.FP32)
        kn = pl.create_tensor([physical_rows, 1024], dtype=pl.FP32)
        decay = pl.create_tensor([physical_rows, 32], dtype=pl.FP32)
        beta = pl.create_tensor([physical_rows, 32], dtype=pl.FP32)
        core = pl.create_tensor([physical_rows, 3072], dtype=pl.BF16)
        gated = pl.create_tensor([physical_rows, 3072], dtype=pl.BF16)
        qkv = pl.create_tensor([physical_rows, 7168], dtype=pl.BF16)
        q = pl.create_tensor([physical_rows, 3072], dtype=pl.BF16)
        k = pl.create_tensor([physical_rows, 512], dtype=pl.BF16)
        gate = pl.create_tensor([physical_rows, 3072], dtype=pl.BF16)
        attended = pl.create_tensor([physical_rows, 3072], dtype=pl.BF16)
        qpacked = pl.create_tensor([physical_rows * 64, 256], dtype=pl.BF16)
        gpacked = pl.create_tensor([physical_rows * 64, 256], dtype=pl.BF16)
        ktail = pl.create_tensor([physical_rows * 256, 256], dtype=pl.BF16)
        vtail = pl.create_tensor([physical_rows * 256, 256], dtype=pl.BF16)
        ids_active = pl.slice(ids, [physical_rows], [0])
        valid = pl.slice(counts, [physical_rows], [0])
        row_ids = pl.slice(rows, [physical_rows], [0])
        pos = pl.slice(positions, [physical_rows], [0])
        lane_ids = pl.slice(slots, [physical_rows], [0])
        cos_rows = pl.slice(cos, [physical_rows, 64], [0, 0])
        sin_rows = pl.slice(sin, [physical_rows, 64], [0, 0])
        embed(ids_active, embedding, row_ids, hidden)
        for layer in pl.range(64):
            gamma = pl.slice(input_gamma, [1, 5120], [layer, 0])
            post = pl.slice(post_gamma, [1, 5120], [layer, 0])
            with pl.scope():
                rms_norm(hidden, gamma, norm, 128)
                if layer % 4 != 3:
                    linear = layer - layer // 4
                    qw = pl.slice(delta_qkv, [5120, 5120], [linear * 5120, 0])
                    zw = pl.slice(delta_z, [3072, 5120], [linear * 3072, 0])
                    aw = pl.slice(delta_a, [128, 5120], [linear * 128, 0])
                    bw = pl.slice(delta_b, [128, 5120], [linear * 128, 0])
                    cw = pl.slice(delta_conv, [4, 5120], [linear * 4, 0])
                    al = pl.slice(delta_a_log, [1, 32], [linear, 0])
                    dt = pl.slice(delta_dt, [1, 32], [linear, 0])
                    nw = pl.slice(delta_norm, [1, 128], [linear, 0])
                    ow = pl.slice(delta_out, [5120, 3072], [linear * 5120, 0])
                    linear_bf16_qz_decode_fixpipe(norm, qw, zw, projected, z, physical_rows)
                    delta_ab_prefill_tiles(norm, aw, bw, al, dt, decay, beta, 0, 1, physical_rows)
                    tree_convolution(projected, cw, parents, count, conv, convolved, linear)
                    delta_normalize(convolved, qn, kn, count)
                    tree_delta(convolved, qn, kn, decay, beta, parents, count, recurrent, core, linear)
                    delta_gate(core, z, nw, gated, count)
                    attention_output_decode_band(gated, ow, partial, physical_rows)
                else:
                    full = layer // 4
                    weight = pl.slice(full_qkv, [7168, 5120], [full * 7168, 0])
                    q_gamma = pl.slice(full_q_gamma, [1, 256], [full, 0])
                    k_gamma = pl.slice(full_k_gamma, [1, 256], [full, 0])
                    ow = pl.slice(full_out, [5120, 3072], [full * 5120, 0])
                    linear_qkv_decode_band(norm, weight, qkv, physical_rows)
                    prepare_heads(qkv, qkv, q_gamma, k_gamma, cos_rows, sin_rows, q, k, gate, 6144)
                    if scratch_page > 0:
                        save_tree_nodes(k, qkv, keys, values, scratch_page, count, full)
                        pack_tree_decode(q, gate, k, qkv, ancestors, pos, keys, values,
                                         qpacked, gpacked, ktail, vtail, anchor, source_page, count, full)
                    else:
                        materialize_tree_tails(k, qkv, ancestors, tail_jobs, keys, values,
                                               tail_count, anchor, source_page, full)
                        gqa_decode_pack(q, gate, valid, row_ids, pos, lane_ids, tables, keys, values,
                                        qpacked, gpacked, ktail, vtail, full)
                    gqa_paged_workers(q, gate, ktail, vtail, valid, row_ids, pos, lane_ids, tables,
                                      keys, values, attended, full, 0, qpacked, gpacked,
                                      False, True, 16, 8, False, 96, 48, striped_prefill=False)
                    attention_output_decode_band(attended, ow, partial, physical_rows)
            tp_sum_with_epilogue(partial, window, signals, attention, rank, layer * 2 + 1,
                                 physical_rows, attention, False, False, False, tp_width)
            residual_add_rms_norm(hidden, attention, post, residual, norm, physical_rows, add_residual=True)
            gate_weight = pl.slice(gate_up, [1, 17408, 5120], [layer, 0, 0])
            down_weight = pl.slice(down, [5120, 8704], [layer * 5120, 0])
            with pl.scope():
                if physical_rows == 16:
                    ffn_gate_up_nz_m16(norm, gate_weight, middle, False)
                else:
                    ffn_gate_up_nz_m32(norm, gate_weight, middle, False)
                mlp_down_decode_band(middle, down_weight, partial, physical_rows, 0)
            tp_sum_with_epilogue(partial, window, signals, hidden, rank, layer * 2 + 2,
                                 physical_rows, residual, True, False, False, tp_width)
        rms_norm(hidden, final_gamma, hidden, 128)
        project_greedy_decisions(hidden, lm_head, valid, decisions, rank, physical_rows)
        tp_finish(signals, rank, 128)


@pl.jit.host
def tree_model_host(
    ids: pl.Tensor[[2, 32], pl.INT32],
    embedding: pl.Tensor[[2, 248320, 5120], pl.BF16], final_gamma: pl.Tensor[[2, 1, 5120], pl.FP32],
    lm_head: pl.Tensor[[2, 124160, 5120], pl.BF16], input_gamma: pl.Tensor[[2, 64, 5120], pl.FP32],
    post_gamma: pl.Tensor[[2, 64, 5120], pl.FP32], gate_up: pl.Tensor[[2, 64, 17408, 5120], pl.BF16],
    down: pl.Tensor[[2, 327680, 8704], pl.BF16], delta_qkv: pl.Tensor[[2, 245760, 5120], pl.BF16],
    delta_z: pl.Tensor[[2, 147456, 5120], pl.BF16], delta_out: pl.Tensor[[2, 245760, 3072], pl.BF16],
    delta_a: pl.Tensor[[2, 6144, 5120], pl.BF16], delta_b: pl.Tensor[[2, 6144, 5120], pl.BF16],
    delta_conv: pl.Tensor[[2, 192, 5120], pl.BF16], delta_a_log: pl.Tensor[[2, 48, 32], pl.BF16],
    delta_dt: pl.Tensor[[2, 48, 32], pl.BF16], delta_norm: pl.Tensor[[2, 48, 128], pl.BF16],
    full_qkv: pl.Tensor[[2, 114688, 5120], pl.BF16], full_q_gamma: pl.Tensor[[2, 16, 256], pl.FP32],
    full_k_gamma: pl.Tensor[[2, 16, 256], pl.FP32], full_out: pl.Tensor[[2, 81920, 3072], pl.BF16],
    counts: pl.Tensor[[2, 32], pl.INT32], rows: pl.Tensor[[2, 32], pl.INT32],
    positions: pl.Tensor[[2, 32], pl.INT32], slots: pl.Tensor[[2, 32], pl.INT32],
    parents: pl.Tensor[[2, 32], pl.INT32], ancestors: pl.Tensor[[2, 32, 16], pl.INT32],
    cos: pl.Tensor[[2, 32, 64], pl.BF16], sin: pl.Tensor[[2, 32, 64], pl.BF16],
    tail_jobs: pl.Tensor[[2, 64, 8], pl.INT32], tables: pl.Tensor[[2, 32, TABLE], pl.INT32],
    conv: pl.InOut[pl.Tensor[[2, 32, 48, 4, 5120], pl.BF16]],
    recurrent: pl.InOut[pl.Tensor[[2, 32, 48, 24, 128, 128], pl.FP32]],
    keys: pl.InOut[pl.Tensor[[2, 17, 2, POOL, 128, 256], pl.BF16]],
    values: pl.InOut[pl.Tensor[[2, 17, 2, POOL, 128, 256], pl.BF16]],
    decisions: pl.Out[pl.Tensor[[2, 32, 16], pl.FP32]],
    count: pl.Scalar[pl.INT32], anchor: pl.Scalar[pl.INT32], source_page: pl.Scalar[pl.INT32],
    tail_count: pl.Scalar[pl.INT32], scratch_page: pl.Scalar[pl.INT32],
    physical_rows: pl.constexpr = 32, tp_width: pl.constexpr = 0,
):
    window_buffer = pld.alloc_window_buffer([16384, 5120], dtype=pl.FP32)
    signal_buffer = pld.alloc_window_buffer([2, 1], dtype=pl.INT32)
    for rank in pl.range(2):
        window = pld.window(window_buffer, [16384, 5120], dtype=pl.FP32)
        signals = pld.window(signal_buffer, [2, 1], dtype=pl.INT32)
        tree_model(ids[rank], embedding[rank], final_gamma[rank], lm_head[rank], input_gamma[rank],
                   post_gamma[rank], gate_up[rank], down[rank], delta_qkv[rank], delta_z[rank],
                   delta_out[rank], delta_a[rank], delta_b[rank], delta_conv[rank], delta_a_log[rank],
                   delta_dt[rank], delta_norm[rank], full_qkv[rank], full_q_gamma[rank], full_k_gamma[rank],
                   full_out[rank], counts[rank], rows[rank], positions[rank], slots[rank], parents[rank],
                   ancestors[rank], cos[rank], sin[rank], tail_jobs[rank], tables[rank],
                   conv[rank], recurrent[rank],
                   keys[rank], values[rank], decisions[rank], window, signals,
                   rank, count, anchor, source_page, tail_count, scratch_page, physical_rows, tp_width, device=rank)
