
from __future__ import annotations

import pypto.language as pl
from ..tp4_attention import CONTEXT
from ..tp4_gdn import CHANNEL_TILE, KEY_HEADS, decay_beta_inline, gated_output_inline
from ..tp4_mesh import DIM, HEADS, PARAM_HEADS, QKV, VALUE_WIDTH
from .narrow8_abi import CHUNK, LANE_SLOTS
from .window_qkv import window_gate_inline, window_qkv_inline

LANES = 8
ROWS = LANES * CHUNK
GROUP_ROWS = 4 * CHUNK
INACTIVE_TILE_ROWS = CHUNK * HEADS // 4
LAYERS = LINEAR_LAYERS = 48
CHECKPOINT_SLOTS_PER_BANK = 4 * LANE_SLOTS
CONV_TILE = 512

@pl.jit.inline
def fused_checkpointed_gdn_8(
        weight_tap_channel: pl.Tensor[[4,QKV], pl.BF16],
        state_tap_channel: pl.Tensor[[4,QKV], pl.BF16],
        conv_arena: pl.InOut[pl.Tensor[[SLOTS * LINEAR_LAYERS, 4, QKV], pl.BF16]],
        projected: pl.Tensor[[ROWS, QKV], pl.BF16],
        log_decay: pl.Tensor[[ROWS, PARAM_HEADS], pl.FP32],
        beta: pl.Tensor[[ROWS, PARAM_HEADS], pl.FP32],
        state_value_key: pl.Tensor[[HEADS,DIM,DIM], pl.FP32],
        output: pl.Tensor[[ROWS,HEADS,DIM], pl.BF16],
        snapshots: pl.InOut[pl.Tensor[[SLOTS * LINEAR_LAYERS, HEADS, DIM, DIM], pl.FP32]],
        layer: pl.Scalar[pl.INDEX],
        token_count: pl.Scalar[pl.INDEX], ROWS: pl.constexpr, VALUE_TILE: pl.constexpr, SLOTS: pl.constexpr,
        CHANNEL_TILE: pl.constexpr, WRITE_SEED: pl.constexpr):
    saved_conv = pl.reshape(conv_arena, [SLOTS * LINEAR_LAYERS * 4, QKV])
    q_norm = pl.create_tensor([ROWS * KEY_HEADS, DIM], dtype=pl.FP32)
    k_norm = pl.create_tensor([ROWS * KEY_HEADS, DIM], dtype=pl.FP32)
    values = pl.create_tensor([ROWS, VALUE_WIDTH], dtype=pl.BF16)
    with pl.spmd(QKV // CHANNEL_TILE, name_hint='tp4_verify_conv_qk') as norm_task:
        column = pl.tile.get_block_idx() * CHANNEL_TILE
        history, q_norm, k_norm, values = window_qkv_inline(
            projected, weight_tap_channel, state_tap_channel, q_norm, k_norm, values,
            column, ROWS, CHANNEL_TILE,
        )
        for step in pl.range(token_count):
            index = (step * LINEAR_LAYERS + layer) * 4
            saved_conv[index:index + 4, column:column + CHANNEL_TILE] = pl.slice(history, [4, CHANNEL_TILE], [step, 0])
        if WRITE_SEED:
            # Verification keeps the final seed in its private workspace.
            # A real lane always contains at least the anchor.
            state_tap_channel[0:4, column:column + CHANNEL_TILE] = pl.slice(
                history, [4, CHANNEL_TILE], [token_count - 1, 0])
    decay_factors = pl.create_tensor([ROWS, PARAM_HEADS], dtype=pl.FP32)
    with pl.spmd(1, name_hint="tp4_gdn_precompute_decay8") as decay_ready:
        row = pl.tile.get_block_idx() * 8
        gate = pl.tile.load(log_decay, [row, 0], [8, PARAM_HEADS])
        decay_factors = pl.tile.store(pl.tile.exp(gate), [row, 0], decay_factors)
    q_tokens = pl.reshape(q_norm, [ROWS, KEY_HEADS * DIM])
    k_tokens = pl.reshape(k_norm, [ROWS, KEY_HEADS * DIM])
    state_rows = pl.reshape(state_value_key, [HEADS * DIM, DIM])
    output_rows = pl.reshape(output, [ROWS, HEADS * DIM])
    saved_rows = pl.reshape(snapshots, [SLOTS * LINEAR_LAYERS * HEADS * DIM, DIM])
    with pl.spmd(HEADS * (DIM // VALUE_TILE), name_hint='tp4_gdn_window_delta_recurrence', deps=[norm_task, decay_ready]):
        task = pl.tile.get_block_idx()
        head = task // (DIM // VALUE_TILE)
        value_start = task % (DIM // VALUE_TILE) * VALUE_TILE
        state_start = head * DIM + value_start
        ones = pl.full([VALUE_TILE, DIM], dtype=pl.FP32, value=1.0)
        staged = pl.full([ROWS, VALUE_TILE], dtype=pl.FP32, value=0.0)
        value_column = head * DIM + value_start
        v_tile = pl.slice(values, [ROWS, VALUE_TILE], [0, value_column])
        key_column = head // (HEADS // KEY_HEADS) * DIM
        queries = pl.reshape(pl.slice(q_tokens, [ROWS, DIM], [0, key_column]), [ROWS * 2, DIM // 2])
        keys = pl.reshape(pl.slice(k_tokens, [ROWS, DIM], [0, key_column]), [ROWS * 2, DIM // 2])
        state = pl.slice(state_rows, [VALUE_TILE, DIM], [state_start, 0])
        for token in pl.range(token_count):
            q = pl.reshape(pl.slice(queries, [2, DIM // 2], [token * 2, 0]), [1, DIM])
            k = pl.reshape(pl.slice(keys, [2, DIM // 2], [token * 2, 0]), [1, DIM])
            v_row = pl.cast(pl.slice(v_tile, [1, VALUE_TILE], [token, 0]), pl.FP32)
            d = pl.read(decay_factors, [token, head])
            b = pl.read(beta, [token, head])
            decayed = pl.mul(state, d)
            remembered = pl.row_sum(pl.col_expand_mul(decayed, k))
            v_col = pl.reshape(v_row, [VALUE_TILE, 1])
            delta = pl.mul(pl.sub(v_col, remembered), b)
            state = pl.add(decayed, pl.col_expand_mul(pl.row_expand_mul(ones, delta), k))
            cursor = (token * LINEAR_LAYERS + layer) * HEADS * DIM + state_start
            saved_rows[cursor:cursor + VALUE_TILE, 0:DIM] = state
            # Use the vector dot-product reduction from native C1 GDN.
            result = pl.reshape(pl.row_sum(pl.col_expand_mul(state, q)), [1, VALUE_TILE])
            staged = pl.assemble(staged, result, [token, 0])
        output_rows[0:ROWS, state_start:state_start + VALUE_TILE] = pl.cast(staged, pl.BF16, mode="rint")
        if WRITE_SEED:
            state_rows[state_start:state_start + VALUE_TILE, 0:DIM] = state
    return output, state_tap_channel, state_value_key, conv_arena, snapshots



@pl.jit.inline
def clear_inactive_gdn_inline(features: pl.Out[pl.Tensor[[CHUNK * HEADS, DIM], pl.BF16]]):
    with pl.spmd(4, name_hint="orthrus_inactive_gdn"):
        first = pl.tile.get_block_idx() * INACTIVE_TILE_ROWS
        out = pl.full([INACTIVE_TILE_ROWS, DIM], dtype=pl.BF16, value=0.0)
        features[first:first + INACTIVE_TILE_ROWS, :] = out
    return features



@pl.jit.inline
def verify_projected_from_seed(
    projected: pl.Tensor[[GROUP_ROWS, QKV], pl.BF16],
    gates: pl.Tensor[[GROUP_ROWS, VALUE_WIDTH], pl.BF16],
    a: pl.Tensor[[GROUP_ROWS, PARAM_HEADS], pl.BF16],
    b: pl.Tensor[[GROUP_ROWS, PARAM_HEADS], pl.BF16],
    weight: pl.Tensor[[4, QKV], pl.BF16],
    a_log: pl.Tensor[[1, PARAM_HEADS], pl.FP32],
    dt: pl.Tensor[[1, PARAM_HEADS], pl.BF16],
    norm: pl.Tensor[[1, DIM], pl.BF16],
    conv_arena: pl.InOut[pl.Tensor[[STATE_SLOTS * 48, 4, QKV], pl.BF16]],
    recurrence_arena: pl.InOut[pl.Tensor[[STATE_SLOTS * 48, HEADS, DIM, DIM], pl.FP32]],
    seed_conv: pl.Tensor,
    seed_recurrent: pl.Tensor,
    seed: pl.Scalar[pl.INDEX],
    snapshot_layer: pl.Scalar[pl.INDEX],
    width: pl.Scalar[pl.INDEX],
    features: pl.Out[pl.Tensor[[CHUNK * HEADS, DIM], pl.BF16]],
    LANE: pl.constexpr,
    STATE_SLOTS: pl.constexpr,
    WRITE_SEED: pl.constexpr,
    RECURRENCE_TILE: pl.constexpr,
    CONV_TILE: pl.constexpr,
):
    row = LANE * CHUNK
    conv_view = pl.slice(seed_conv, [1, 4, QKV], [seed, 0, 0])
    state_view = pl.slice(seed_recurrent, [1, HEADS, DIM, DIM], [seed, 0, 0, 0])
    conv: pl.Tensor[[4, QKV], pl.BF16] = pl.reshape(conv_view, [4, QKV])
    state: pl.Tensor[[HEADS, DIM, DIM], pl.FP32] = pl.reshape(state_view, [HEADS, DIM, DIM])
    qkv = pl.slice(projected, [CHUNK, QKV], [row, 0])
    z = pl.slice(gates, [CHUNK, VALUE_WIDTH], [row, 0])
    local_a = pl.slice(a, [CHUNK, PARAM_HEADS], [row, 0])
    local_b = pl.slice(b, [CHUNK, PARAM_HEADS], [row, 0])
    decay = pl.create_tensor([CHUNK, PARAM_HEADS], dtype=pl.FP32)
    beta = pl.create_tensor([CHUNK, PARAM_HEADS], dtype=pl.FP32)
    decay, beta = decay_beta_inline(local_a, local_b, a_log, dt, decay, beta, CHUNK, True)
    core = pl.create_tensor([CHUNK, HEADS, DIM], dtype=pl.BF16)
    core, conv, state, conv_arena, recurrence_arena = fused_checkpointed_gdn_8(
        weight, conv, conv_arena, qkv, decay, beta, state, core, recurrence_arena,
        snapshot_layer, width, CHUNK, RECURRENCE_TILE, STATE_SLOTS, 512, WRITE_SEED,
    )
    return window_gate_inline(core, z, norm, features, CHUNK)



@pl.jit.inline
def gather_gdn_inline(
    features: pl.Tensor[[ROWS * HEADS, DIM], pl.BF16],
    gdn_0: pl.Tensor[[CHUNK * HEADS, DIM], pl.BF16],
    gdn_1: pl.Tensor[[CHUNK * HEADS, DIM], pl.BF16],
    gdn_2: pl.Tensor[[CHUNK * HEADS, DIM], pl.BF16],
    gdn_3: pl.Tensor[[CHUNK * HEADS, DIM], pl.BF16],
    GROUP: pl.constexpr,
):
    with pl.spmd(HEADS, name_hint="tp4_wide_gdn_gather"):
        start = pl.tile.get_block_idx() * CHUNK
        dst = GROUP * GROUP_ROWS * HEADS + start
        features[dst:dst + CHUNK, :] = pl.slice(gdn_0, [CHUNK, DIM], [start, 0])
        features[dst + CHUNK * HEADS:dst + CHUNK * HEADS + CHUNK, :] = pl.slice(gdn_1, [CHUNK, DIM], [start, 0])
        features[dst + 2 * CHUNK * HEADS:dst + 2 * CHUNK * HEADS + CHUNK, :] = pl.slice(gdn_2, [CHUNK, DIM], [start, 0])
        features[dst + 3 * CHUNK * HEADS:dst + 3 * CHUNK * HEADS + CHUNK, :] = pl.slice(gdn_3, [CHUNK, DIM], [start, 0])
    return features



@pl.jit.inline
def target_gdn_lane_inline(
    projected: pl.Tensor[[GROUP_ROWS, QKV], pl.BF16],
    z: pl.Tensor[[GROUP_ROWS, VALUE_WIDTH], pl.BF16],
    gate_a: pl.Tensor[[GROUP_ROWS, PARAM_HEADS], pl.BF16],
    gate_b: pl.Tensor[[GROUP_ROWS, PARAM_HEADS], pl.BF16],
    conv_w: pl.Tensor[[4, QKV], pl.BF16],
    a_log: pl.Tensor[[1, PARAM_HEADS], pl.FP32],
    dt: pl.Tensor[[1, PARAM_HEADS], pl.BF16],
    norm: pl.Tensor[[1, DIM], pl.BF16],
    conv: pl.InOut[pl.Tensor[[CHECKPOINT_SLOTS_PER_BANK * LAYERS, 4, QKV], pl.BF16]],
    recurrent: pl.InOut[pl.Tensor[[CHECKPOINT_SLOTS_PER_BANK * LAYERS, HEADS, DIM, DIM], pl.FP32]],
    live_conv: pl.Tensor[[LANES * LAYERS, 4, QKV], pl.BF16],
    live_recurrence: pl.Tensor[[LANES * LAYERS, HEADS, DIM, DIM], pl.FP32],
    layer: pl.Scalar[pl.INDEX],
    width: pl.Scalar[pl.INDEX],
    live_slot: pl.Scalar[pl.INDEX],
    LANE: pl.constexpr,
    GROUP: pl.constexpr,
    READONLY_TARGET: pl.constexpr,
):
    # Only the last three lanes can be placeholders. A live verifier
    # always includes an anchor and at least one draft token.
    features = pl.create_tensor([CHUNK * HEADS, DIM], dtype=pl.BF16)
    if CONTEXT == 4096 and GROUP == 1 and LANE != 0 and width == 1:
        features = clear_inactive_gdn_inline(features)
    else:
        features = verify_projected_from_seed(
            projected, z, gate_a, gate_b, conv_w, a_log, dt, norm, conv, recurrent,
            live_conv, live_recurrence, live_slot * LAYERS + layer,
            LANE * LANE_SLOTS * LAYERS + layer, width, features, LANE, CHECKPOINT_SLOTS_PER_BANK, False, 64, CONV_TILE,
        )
    return features



@pl.jit.inline
def target_gdn_group_inline(
    projected: pl.Tensor[[ROWS, QKV], pl.BF16],
    z: pl.Tensor[[ROWS, VALUE_WIDTH], pl.BF16],
    gate_a: pl.Tensor[[ROWS, PARAM_HEADS], pl.BF16],
    gate_b: pl.Tensor[[ROWS, PARAM_HEADS], pl.BF16],
    conv_w: pl.Tensor[[4, QKV], pl.BF16],
    a_log: pl.Tensor[[1, PARAM_HEADS], pl.FP32],
    dt: pl.Tensor[[1, PARAM_HEADS], pl.BF16],
    norm: pl.Tensor[[1, DIM], pl.BF16],
    conv: pl.InOut[pl.Tensor[[CHECKPOINT_SLOTS_PER_BANK * LAYERS, 4, QKV], pl.BF16]],
    recurrent: pl.InOut[pl.Tensor[[CHECKPOINT_SLOTS_PER_BANK * LAYERS, HEADS, DIM, DIM], pl.FP32]],
    live_conv: pl.Tensor[[LANES * LAYERS, 4, QKV], pl.BF16],
    live_recurrence: pl.Tensor[[LANES * LAYERS, HEADS, DIM, DIM], pl.FP32],
    features: pl.Tensor[[ROWS * HEADS, DIM], pl.BF16],
    layer: pl.Scalar[pl.INDEX],
    width_0: pl.Scalar[pl.INDEX], width_1: pl.Scalar[pl.INDEX],
    width_2: pl.Scalar[pl.INDEX], width_3: pl.Scalar[pl.INDEX],
    live_0: pl.Scalar[pl.INDEX], live_1: pl.Scalar[pl.INDEX],
    live_2: pl.Scalar[pl.INDEX], live_3: pl.Scalar[pl.INDEX],
    GROUP: pl.constexpr,
    READONLY_TARGET: pl.constexpr,
):
    row_base = GROUP * GROUP_ROWS
    # The projection view and the independent state bank both select this group.
    p = pl.slice(projected, [GROUP_ROWS, QKV], [row_base, 0])
    g = pl.slice(z, [GROUP_ROWS, VALUE_WIDTH], [row_base, 0])
    a = pl.slice(gate_a, [GROUP_ROWS, PARAM_HEADS], [row_base, 0])
    b = pl.slice(gate_b, [GROUP_ROWS, PARAM_HEADS], [row_base, 0])
    gdn_0 = target_gdn_lane_inline(p, g, a, b, conv_w, a_log, dt, norm, conv, recurrent,
                                   live_conv, live_recurrence, layer, width_0, live_0, 0, GROUP, READONLY_TARGET)
    gdn_1 = target_gdn_lane_inline(p, g, a, b, conv_w, a_log, dt, norm, conv, recurrent,
                                   live_conv, live_recurrence, layer, width_1, live_1, 1, GROUP, READONLY_TARGET)
    gdn_2 = target_gdn_lane_inline(p, g, a, b, conv_w, a_log, dt, norm, conv, recurrent,
                                   live_conv, live_recurrence, layer, width_2, live_2, 2, GROUP, READONLY_TARGET)
    gdn_3 = target_gdn_lane_inline(p, g, a, b, conv_w, a_log, dt, norm, conv, recurrent,
                                   live_conv, live_recurrence, layer, width_3, live_3, 3, GROUP, READONLY_TARGET)
    return gather_gdn_inline(features, gdn_0, gdn_1, gdn_2, gdn_3, GROUP)
