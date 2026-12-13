
from __future__ import annotations

import pypto.language as pl
import pypto.language.distributed as pld

from ..tp4_embedding_local import local_embeddings
from ..tp4_ffn import LOCAL
from ..tp4_gdn import gdn_project_gates
from ..tp4_greedy import PACK
from ..tp4_mesh import (BLOCK_SIZE, DIM, GATE_ROWS, HEADS, HEAD_DIM, HIDDEN, HIDDEN_SIZE,
                        PAGES, PARAM_HEADS, POOL_BLOCKS, QKV, Q_PROJECTED, Q_WIDTH, RANKS,
                        REDUCE_WORKERS, ROTARY, VALUE_WIDTH, VOCAB)
from .eight_lane_abi import M128_LEAVES
from .narrow8_abi import CHUNK, LANES, MASK_COLS, ROWS, LOGITS_STUB_COLUMNS as LOGIT_COLUMNS
from .narrow8_attention import wide_attention_inline
from .narrow8_gdn import CHECKPOINT_SLOTS_PER_BANK, target_gdn_group_inline
from .narrow8_reduce import reduce_target_residual
from .narrow8_vocab import select_eight_fused_vocab
from .packed_norm import mesh_norm_eight_inline as mesh_norm_panel_inline
from .panel_ffn import BANK_SHAPE, BANK_LAYOUT, STACKED_SHAPE, project_ffn_nz as project_layer
from .projection_eight import project_attention_window as project_attention
from .window_qkv import window_projection_inline as tp4_packed_gdn_qkv_z

COMM_ROWS = WINDOW_ROWS = ROWS
WINDOW_COLS = HIDDEN

@pl.jit
def narrow8_target_rank(
    ids: pl.Tensor[[ROWS], pl.INT32],
    embedding: pl.Tensor[[VOCAB * RANKS, HIDDEN], pl.BF16],
    final_gamma: pl.Tensor[[1, HIDDEN], pl.FP32],
    lm_head: pl.Tensor[[VOCAB, HIDDEN], pl.BF16],
    input_gamma: pl.Tensor[[64, HIDDEN], pl.FP32],
    post_gamma: pl.Tensor[[64, HIDDEN], pl.FP32],
    mlp_gate: pl.Tensor[BANK_SHAPE, pl.BF16, BANK_LAYOUT],
    mlp_up: pl.Tensor[BANK_SHAPE, pl.BF16, BANK_LAYOUT],
    mlp_down: pl.Tensor[[64 * HIDDEN, LOCAL], pl.BF16],
    gdn_qkv_z: pl.Tensor[[48 * (QKV + VALUE_WIDTH), HIDDEN], pl.BF16],
    gdn_a: pl.Tensor[[48 * GATE_ROWS, HIDDEN], pl.BF16],
    gdn_b: pl.Tensor[[48 * GATE_ROWS, HIDDEN], pl.BF16],
    gdn_conv: pl.Tensor[[48 * 4, QKV], pl.BF16],
    gdn_a_log: pl.Tensor[[48, PARAM_HEADS], pl.FP32],
    gdn_dt: pl.Tensor[[48, PARAM_HEADS], pl.BF16],
    gdn_norm: pl.Tensor[[48, DIM], pl.BF16],
    gdn_out: pl.Tensor[[48 * HIDDEN, VALUE_WIDTH], pl.BF16],
    full_qkv: pl.Tensor[[16 * (Q_PROJECTED + 2 * HEAD_DIM), HIDDEN], pl.BF16],
    q_gamma: pl.Tensor[[16, HEAD_DIM], pl.FP32],
    k_gamma: pl.Tensor[[16, HEAD_DIM], pl.FP32],
    full_out: pl.Tensor[[16 * HIDDEN, Q_WIDTH], pl.BF16],
    cos: pl.Tensor[[ROWS, ROTARY], pl.BF16],
    sin: pl.Tensor[[ROWS, ROTARY], pl.BF16],
    mask: pl.Tensor[[ROWS, MASK_COLS], pl.FP32],
    tables: pl.Tensor[[LANES, PAGES], pl.INT32],
    conv_state_0: pl.InOut[pl.Tensor[[CHECKPOINT_SLOTS_PER_BANK * 48, 4, QKV], pl.BF16]],
    recurrent_0: pl.InOut[pl.Tensor[[CHECKPOINT_SLOTS_PER_BANK * 48, HEADS, DIM, DIM], pl.FP32]],
    conv_state_1: pl.InOut[pl.Tensor[[CHECKPOINT_SLOTS_PER_BANK * 48, 4, QKV], pl.BF16]],
    recurrent_1: pl.InOut[pl.Tensor[[CHECKPOINT_SLOTS_PER_BANK * 48, HEADS, DIM, DIM], pl.FP32]],
    live_conv: pl.Tensor[[LANES * 48, 4, QKV], pl.BF16],
    live_recurrence: pl.Tensor[[LANES * 48, HEADS, DIM, DIM], pl.FP32],
    key_pool: pl.InOut[pl.Tensor[[16, POOL_BLOCKS, BLOCK_SIZE, HEAD_DIM], pl.BF16]],
    value_pool: pl.InOut[pl.Tensor[[16, POOL_BLOCKS, BLOCK_SIZE, HEAD_DIM], pl.BF16]],
    logits: pl.Out[pl.Tensor[[LANES, CHUNK, LOGIT_COLUMNS], pl.BF16]],
    candidates: pl.Out[pl.Tensor[[LANES, CHUNK * M128_LEAVES, PACK], pl.FP32]],
    partial: pl.InOut[pld.DistributedTensor[[WINDOW_ROWS, WINDOW_COLS], pl.FP32]],
    signal: pl.InOut[pld.DistributedTensor[[RANKS * REDUCE_WORKERS, 1], pl.INT32]],
    offset_0: pl.Scalar[pl.INDEX],
    offset_1: pl.Scalar[pl.INDEX],
    offset_2: pl.Scalar[pl.INDEX],
    offset_3: pl.Scalar[pl.INDEX],
    offset_4: pl.Scalar[pl.INDEX],
    offset_5: pl.Scalar[pl.INDEX],
    offset_6: pl.Scalar[pl.INDEX],
    offset_7: pl.Scalar[pl.INDEX],
    width_0: pl.Scalar[pl.INDEX],
    width_1: pl.Scalar[pl.INDEX],
    width_2: pl.Scalar[pl.INDEX],
    width_3: pl.Scalar[pl.INDEX],
    width_4: pl.Scalar[pl.INDEX],
    width_5: pl.Scalar[pl.INDEX],
    width_6: pl.Scalar[pl.INDEX],
    width_7: pl.Scalar[pl.INDEX],
    live_0: pl.Scalar[pl.INDEX],
    live_1: pl.Scalar[pl.INDEX],
    live_2: pl.Scalar[pl.INDEX],
    live_3: pl.Scalar[pl.INDEX],
    live_4: pl.Scalar[pl.INDEX],
    live_5: pl.Scalar[pl.INDEX],
    live_6: pl.Scalar[pl.INDEX],
    live_7: pl.Scalar[pl.INDEX],
    select_0: pl.Scalar[pl.INDEX],
    select_1: pl.Scalar[pl.INDEX],
    select_2: pl.Scalar[pl.INDEX],
    select_3: pl.Scalar[pl.INDEX],
    select_4: pl.Scalar[pl.INDEX],
    select_5: pl.Scalar[pl.INDEX],
    select_6: pl.Scalar[pl.INDEX],
    select_7: pl.Scalar[pl.INDEX],
    WINDOW_REDUCE_WORKERS: pl.constexpr,
    FUSED_FFN: pl.constexpr,
    SHARED_VERIFY_ATTENTION: pl.constexpr,
    PACKED_VOCAB: pl.constexpr,
    AR_TARGET_ATTENTION: pl.constexpr,
    READONLY_TARGET: pl.constexpr,
) -> pld.DistributedTensor[[RANKS * REDUCE_WORKERS, 1], pl.INT32]:
    pl.static_assert(READONLY_TARGET and SHARED_VERIFY_ATTENTION and PACKED_VOCAB
                     and not AR_TARGET_ATTENTION and FUSED_FFN, "8x8 only supports native 4K greedy")
    hidden = pl.create_tensor([ROWS, HIDDEN], dtype=pl.BF16)
    hidden = local_embeddings(ids, embedding, hidden, ROWS, ROWS)
    layer_hidden = hidden
    layer_partial = partial
    layer_signal = signal
    final_hidden = hidden

    for layer, (layer_hidden, layer_partial, layer_signal) in pl.range(
        64, init_values=(hidden, partial, signal)
    ):
        input_norm = pl.slice(input_gamma, [1, HIDDEN], [layer, 0])
        post_norm = pl.slice(post_gamma, [1, HIDDEN], [layer, 0])
        if layer % 4 < 3:
            ix = layer - layer // 4
            start = ix * (QKV + VALUE_WIDTH)
            qkv_z = pl.slice(gdn_qkv_z, [QKV + VALUE_WIDTH, HIDDEN], [start, 0])
            a = pl.slice(gdn_a, [GATE_ROWS, HIDDEN], [ix * GATE_ROWS, 0])
            b = pl.slice(gdn_b, [GATE_ROWS, HIDDEN], [ix * GATE_ROWS, 0])
            conv_w = pl.slice(gdn_conv, [4, QKV], [ix * 4, 0])
            a_log = pl.slice(gdn_a_log, [1, PARAM_HEADS], [ix, 0])
            dt = pl.slice(gdn_dt, [1, PARAM_HEADS], [ix, 0])
            norm = pl.slice(gdn_norm, [1, DIM], [ix, 0])
            attention_input = pl.create_tensor([ROWS, HIDDEN], dtype=pl.BF16)
            attention_input = mesh_norm_panel_inline(layer_hidden, input_norm, attention_input, ROWS)
            projected = pl.create_tensor([ROWS, QKV], dtype=pl.BF16)
            gates = pl.create_tensor([ROWS, VALUE_WIDTH], dtype=pl.BF16)
            projected, gates = tp4_packed_gdn_qkv_z(attention_input, qkv_z, projected, gates, ROWS)
            gdn_features = pl.create_tensor([ROWS * HEADS, DIM], dtype=pl.BF16)
            projected_a, projected_b = gdn_project_gates(attention_input, a, b, ROWS)
            gdn_features = target_gdn_group_inline(
                projected, gates, projected_a, projected_b, conv_w, a_log, dt, norm,
                conv_state_0, recurrent_0, live_conv, live_recurrence,
                gdn_features, ix, width_0, width_1, width_2, width_3,
                live_0, live_1, live_2, live_3, 0, READONLY_TARGET,
            )
            gdn_features = target_gdn_group_inline(
                projected, gates, projected_a, projected_b, conv_w, a_log, dt, norm,
                conv_state_1, recurrent_1, live_conv, live_recurrence,
                gdn_features, ix, width_4, width_5, width_6, width_7,
                live_4, live_5, live_6, live_7, 1, READONLY_TARGET,
            )
            w = pl.slice(gdn_out, [HIDDEN, VALUE_WIDTH], [ix * HIDDEN, 0])
            gdn_rows: pl.Tensor[[ROWS, VALUE_WIDTH], pl.BF16] = pl.reshape(
                gdn_features, [ROWS, VALUE_WIDTH])
            attention_written = project_attention(gdn_rows, w, layer_partial, ROWS, COMM_ROWS)
        else:
            group = layer // 4
            start = group * (Q_PROJECTED + 2 * HEAD_DIM)
            qkv = pl.slice(full_qkv, [Q_PROJECTED + 2 * HEAD_DIM, HIDDEN], [start, 0])
            q_norm = pl.slice(q_gamma, [1, HEAD_DIM], [group, 0])
            k_norm = pl.slice(k_gamma, [1, HEAD_DIM], [group, 0])
            key_view = pl.slice(key_pool, [1, POOL_BLOCKS, BLOCK_SIZE, HEAD_DIM], [group, 0, 0, 0])
            value_view = pl.slice(value_pool, [1, POOL_BLOCKS, BLOCK_SIZE, HEAD_DIM], [group, 0, 0, 0])
            keys = pl.reshape(key_view, [POOL_BLOCKS, BLOCK_SIZE, HEAD_DIM])
            values = pl.reshape(value_view, [POOL_BLOCKS, BLOCK_SIZE, HEAD_DIM])
            keys, values, full_features = wide_attention_inline(
                layer_hidden, input_norm, qkv, q_norm, k_norm, cos, sin, mask, tables, keys, values,
                offset_0, offset_1, offset_2, offset_3, offset_4, offset_5, offset_6, offset_7,
                width_0, width_1, width_2, width_3, width_4, width_5, width_6, width_7, SHARED_VERIFY_ATTENTION,
                AR_TARGET_ATTENTION,
            )
            w = pl.slice(full_out, [HIDDEN, Q_WIDTH], [group * HIDDEN, 0])
            attention_written = project_attention(full_features, w, layer_partial, ROWS, COMM_ROWS)
        residual = pl.create_tensor([ROWS, HIDDEN], dtype=pl.BF16)
        attention_partial, attention_signal, residual = reduce_target_residual(
            attention_written, layer_signal, layer_hidden, residual,
            width_0, width_1, width_2, width_3, width_4, width_5, width_6, width_7,
            WINDOW_ROWS, WINDOW_COLS, True, ROWS, REDUCE_WORKERS,
        )
        normalized = pl.create_tensor([ROWS, HIDDEN], dtype=pl.BF16)
        normalized = mesh_norm_panel_inline(residual, post_norm, normalized, ROWS)
        down_weight = pl.slice(mlp_down, [HIDDEN, LOCAL], [layer * HIDDEN, 0])
        ffn_output = project_layer(normalized, mlp_gate, mlp_up, down_weight, attention_partial, layer, ROWS, COMM_ROWS, CHUNK, FUSED_FFN)
        ffn_partial, next_signal, next_hidden = reduce_target_residual(
            ffn_output, attention_signal, residual, layer_hidden,
            width_0, width_1, width_2, width_3, width_4, width_5, width_6, width_7,
            WINDOW_ROWS, WINDOW_COLS, True, ROWS, REDUCE_WORKERS,
        )
        final_hidden, final_partial, final_signal = pl.yield_(next_hidden, ffn_partial, next_signal)

    select_eight_fused_vocab(
        final_hidden, final_gamma, lm_head, logits, candidates,
        select_0, select_1, select_2, select_3, select_4, select_5, select_6, select_7, PACKED_VOCAB,
    )
    return final_signal



@pl.jit.host
def narrow8_target_forward(
    ids: pl.Tensor[[RANKS, ROWS], pl.INT32],
    embedding: pl.Tensor[[RANKS, VOCAB * RANKS, HIDDEN], pl.BF16],
    final_gamma: pl.Tensor[[RANKS, 1, HIDDEN], pl.FP32],
    lm_head: pl.Tensor[[RANKS, VOCAB, HIDDEN], pl.BF16],
    input_gamma: pl.Tensor[[RANKS, 64, HIDDEN], pl.FP32],
    post_gamma: pl.Tensor[[RANKS, 64, HIDDEN], pl.FP32],
    mlp_gate: pl.Tensor[STACKED_SHAPE, pl.BF16],
    mlp_up: pl.Tensor[STACKED_SHAPE, pl.BF16],
    mlp_down: pl.Tensor[[RANKS, 64 * HIDDEN, LOCAL], pl.BF16],
    gdn_qkv_z: pl.Tensor[[RANKS, 48 * (QKV + VALUE_WIDTH), HIDDEN], pl.BF16],
    gdn_a: pl.Tensor[[RANKS, 48 * GATE_ROWS, HIDDEN], pl.BF16],
    gdn_b: pl.Tensor[[RANKS, 48 * GATE_ROWS, HIDDEN], pl.BF16],
    gdn_conv: pl.Tensor[[RANKS, 48 * 4, QKV], pl.BF16],
    gdn_a_log: pl.Tensor[[RANKS, 48, PARAM_HEADS], pl.FP32],
    gdn_dt: pl.Tensor[[RANKS, 48, PARAM_HEADS], pl.BF16],
    gdn_norm: pl.Tensor[[RANKS, 48, DIM], pl.BF16],
    gdn_out: pl.Tensor[[RANKS, 48 * HIDDEN, VALUE_WIDTH], pl.BF16],
    full_qkv: pl.Tensor[[RANKS, 16 * (Q_PROJECTED + 2 * HEAD_DIM), HIDDEN], pl.BF16],
    q_gamma: pl.Tensor[[RANKS, 16, HEAD_DIM], pl.FP32],
    k_gamma: pl.Tensor[[RANKS, 16, HEAD_DIM], pl.FP32],
    full_out: pl.Tensor[[RANKS, 16 * HIDDEN, Q_WIDTH], pl.BF16],
    cos: pl.Tensor[[RANKS, ROWS, ROTARY], pl.BF16],
    sin: pl.Tensor[[RANKS, ROWS, ROTARY], pl.BF16],
    mask: pl.Tensor[[RANKS, ROWS, MASK_COLS], pl.FP32],
    tables: pl.Tensor[[RANKS, LANES, PAGES], pl.INT32],
    conv_state_0: pl.InOut[pl.Tensor[[RANKS, CHECKPOINT_SLOTS_PER_BANK * 48, 4, QKV], pl.BF16]],
    recurrent_0: pl.InOut[pl.Tensor[[RANKS, CHECKPOINT_SLOTS_PER_BANK * 48, HEADS, DIM, DIM], pl.FP32]],
    conv_state_1: pl.InOut[pl.Tensor[[RANKS, CHECKPOINT_SLOTS_PER_BANK * 48, 4, QKV], pl.BF16]],
    recurrent_1: pl.InOut[pl.Tensor[[RANKS, CHECKPOINT_SLOTS_PER_BANK * 48, HEADS, DIM, DIM], pl.FP32]],
    live_conv: pl.Tensor[[RANKS, LANES * 48, 4, QKV], pl.BF16],
    live_recurrence: pl.Tensor[[RANKS, LANES * 48, HEADS, DIM, DIM], pl.FP32],
    key_pool: pl.InOut[pl.Tensor[[RANKS, 16, POOL_BLOCKS, BLOCK_SIZE, HEAD_DIM], pl.BF16]],
    value_pool: pl.InOut[pl.Tensor[[RANKS, 16, POOL_BLOCKS, BLOCK_SIZE, HEAD_DIM], pl.BF16]],
    logits: pl.Out[pl.Tensor[[RANKS, LANES, CHUNK, LOGIT_COLUMNS], pl.BF16]],
    candidates: pl.Out[pl.Tensor[[RANKS, LANES, CHUNK * M128_LEAVES, PACK], pl.FP32]],
    offset_0: pl.Scalar[pl.INDEX],
    offset_1: pl.Scalar[pl.INDEX],
    offset_2: pl.Scalar[pl.INDEX],
    offset_3: pl.Scalar[pl.INDEX],
    offset_4: pl.Scalar[pl.INDEX],
    offset_5: pl.Scalar[pl.INDEX],
    offset_6: pl.Scalar[pl.INDEX],
    offset_7: pl.Scalar[pl.INDEX],
    width_0: pl.Scalar[pl.INDEX],
    width_1: pl.Scalar[pl.INDEX],
    width_2: pl.Scalar[pl.INDEX],
    width_3: pl.Scalar[pl.INDEX],
    width_4: pl.Scalar[pl.INDEX],
    width_5: pl.Scalar[pl.INDEX],
    width_6: pl.Scalar[pl.INDEX],
    width_7: pl.Scalar[pl.INDEX],
    live_0: pl.Scalar[pl.INDEX],
    live_1: pl.Scalar[pl.INDEX],
    live_2: pl.Scalar[pl.INDEX],
    live_3: pl.Scalar[pl.INDEX],
    live_4: pl.Scalar[pl.INDEX],
    live_5: pl.Scalar[pl.INDEX],
    live_6: pl.Scalar[pl.INDEX],
    live_7: pl.Scalar[pl.INDEX],
    select_0: pl.Scalar[pl.INDEX],
    select_1: pl.Scalar[pl.INDEX],
    select_2: pl.Scalar[pl.INDEX],
    select_3: pl.Scalar[pl.INDEX],
    select_4: pl.Scalar[pl.INDEX],
    select_5: pl.Scalar[pl.INDEX],
    select_6: pl.Scalar[pl.INDEX],
    select_7: pl.Scalar[pl.INDEX],
    WINDOW_REDUCE_WORKERS: pl.constexpr,
    FUSED_FFN: pl.constexpr,
    SHARED_VERIFY_ATTENTION: pl.constexpr,
    PACKED_VOCAB: pl.constexpr,
    AR_TARGET_ATTENTION: pl.constexpr,
    READONLY_TARGET: pl.constexpr,
) -> pl.Tensor[[RANKS, LANES, CHUNK * M128_LEAVES, PACK], pl.FP32]:
    data_buffer = pld.alloc_window_buffer(COMM_ROWS * HIDDEN_SIZE * pl.FP32.get_byte())
    signal_buffer = pld.alloc_window_buffer(RANKS * REDUCE_WORKERS * pl.INT32.get_byte())
    for worker in pl.range(RANKS):
        data = pld.window(data_buffer, [WINDOW_ROWS, WINDOW_COLS], dtype=pl.FP32)
        signal = pld.window(signal_buffer, [RANKS * REDUCE_WORKERS, 1], dtype=pl.INT32)
        signal = narrow8_target_rank(
            ids[worker], embedding[worker], final_gamma[worker], lm_head[worker], input_gamma[worker], post_gamma[worker],
            mlp_gate[worker], mlp_up[worker], mlp_down[worker], gdn_qkv_z[worker], gdn_a[worker],
            gdn_b[worker], gdn_conv[worker], gdn_a_log[worker], gdn_dt[worker], gdn_norm[worker], gdn_out[worker],
            full_qkv[worker], q_gamma[worker], k_gamma[worker], full_out[worker],
            cos[worker], sin[worker], mask[worker], tables[worker],
            conv_state_0[worker], recurrent_0[worker], conv_state_1[worker], recurrent_1[worker],
            live_conv[worker], live_recurrence[worker], key_pool[worker], value_pool[worker],
            logits[worker], candidates[worker], data, signal,
            offset_0, offset_1, offset_2, offset_3,
            offset_4, offset_5, offset_6, offset_7,
            width_0, width_1, width_2, width_3,
            width_4, width_5, width_6, width_7,
            live_0, live_1, live_2, live_3, live_4, live_5, live_6, live_7,
            select_0, select_1, select_2, select_3,
            select_4, select_5, select_6, select_7,
            WINDOW_REDUCE_WORKERS, FUSED_FFN, SHARED_VERIFY_ATTENTION, PACKED_VOCAB,
            AR_TARGET_ATTENTION, READONLY_TARGET, device=worker,
        )
    return candidates
