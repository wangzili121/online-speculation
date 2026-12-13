"""Only the native K16 causal attention leaf is padded to preserve its route."""
from __future__ import annotations

import pypto.language as pl

from ..tp4_attention import project_qkv_packed_inline
from ..tp4_mesh import BLOCK_SIZE, HEAD_DIM, HIDDEN, PAGES, POOL_BLOCKS, Q_PROJECTED, Q_WIDTH, ROTARY
from .narrow8_abi import CHUNK, LANES, MASK_COLS, ROWS
from .packed import CHUNK as ATTN_WIDTH, attention_for_slot_inline
from .packed_norm import mesh_norm_eight_inline

PAIR_ROWS = 2 * CHUNK
PADDED_PAIR = 2 * ATTN_WIDTH


@pl.jit.inline
def attention_pair(
    q: pl.Tensor[[ROWS, Q_WIDTH], pl.BF16],
    k: pl.Tensor[[ROWS, HEAD_DIM], pl.BF16],
    v: pl.Tensor[[ROWS, HEAD_DIM], pl.BF16],
    gate: pl.Tensor[[ROWS, Q_WIDTH], pl.BF16],
    mask: pl.Tensor[[ROWS, MASK_COLS], pl.FP32],
    tables: pl.Tensor[[LANES, PAGES], pl.INT32],
    keys: pl.InOut[pl.Tensor[[POOL_BLOCKS, BLOCK_SIZE, HEAD_DIM], pl.BF16]],
    values: pl.InOut[pl.Tensor[[POOL_BLOCKS, BLOCK_SIZE, HEAD_DIM], pl.BF16]],
    features: pl.Out[pl.Tensor[[ROWS, Q_WIDTH], pl.BF16]],
    offset_0: pl.Scalar[pl.INDEX], offset_1: pl.Scalar[pl.INDEX],
    width_0: pl.Scalar[pl.INDEX], width_1: pl.Scalar[pl.INDEX],
    PAIR: pl.constexpr,
):
    q_pad = pl.create_tensor([PADDED_PAIR, Q_WIDTH], dtype=pl.BF16)
    k_pad = pl.create_tensor([PADDED_PAIR, HEAD_DIM], dtype=pl.BF16)
    v_pad = pl.create_tensor([PADDED_PAIR, HEAD_DIM], dtype=pl.BF16)
    gate_pad = pl.create_tensor([PADDED_PAIR, Q_WIDTH], dtype=pl.BF16)
    mask_pad = pl.create_tensor([PADDED_PAIR, MASK_COLS], dtype=pl.FP32)
    with pl.spmd(PAIR_ROWS, name_hint="narrow8_attention_pad"):
        row = pl.tile.get_block_idx()
        src = PAIR * PAIR_ROWS + row
        dst = row // CHUNK * ATTN_WIDTH + row % CHUNK
        q_pad = pl.store(pl.load(q, [src, 0], [1, Q_WIDTH]), [dst, 0], q_pad)
        k_pad = pl.store(pl.load(k, [src, 0], [1, HEAD_DIM]), [dst, 0], k_pad)
        v_pad = pl.store(pl.load(v, [src, 0], [1, HEAD_DIM]), [dst, 0], v_pad)
        gate_pad = pl.store(pl.load(gate, [src, 0], [1, Q_WIDTH]), [dst, 0], gate_pad)
        mask_pad = pl.store(pl.load(mask, [src, 0], [1, MASK_COLS]), [dst, 0], mask_pad)
        q_zero = pl.tile.cast(pl.tile.full([1, Q_WIDTH], pl.FP32, 0.0), pl.BF16, mode="rint")
        kv_zero = pl.tile.cast(pl.tile.full([1, HEAD_DIM], pl.FP32, 0.0), pl.BF16, mode="rint")
        mask_zero = pl.tile.full([1, MASK_COLS], pl.FP32, 0.0)
        q_pad = pl.store(q_zero, [dst + CHUNK, 0], q_pad)
        k_pad = pl.store(kv_zero, [dst + CHUNK, 0], k_pad)
        v_pad = pl.store(kv_zero, [dst + CHUNK, 0], v_pad)
        gate_pad = pl.store(q_zero, [dst + CHUNK, 0], gate_pad)
        mask_pad = pl.store(mask_zero, [dst + CHUNK, 0], mask_pad)

    keys, values, left = attention_for_slot_inline(
        q_pad, k_pad, v_pad, gate_pad, mask_pad, tables[2 * PAIR], keys, values, offset_0, width_0, 0,
    )
    keys, values, right = attention_for_slot_inline(
        q_pad, k_pad, v_pad, gate_pad, mask_pad, tables[2 * PAIR + 1], keys, values, offset_1, width_1, ATTN_WIDTH,
    )
    with pl.spmd(CHUNK, name_hint="narrow8_attention_gather"):
        row = pl.tile.get_block_idx()
        dst = PAIR * PAIR_ROWS + row
        features[dst:dst + 1, :] = pl.slice(left, [1, Q_WIDTH], [row, 0])
        features[dst + CHUNK:dst + CHUNK + 1, :] = pl.slice(right, [1, Q_WIDTH], [row, 0])
    return keys, values, features


@pl.jit.inline
def wide_attention_inline(
    hidden: pl.Tensor[[ROWS, HIDDEN], pl.BF16],
    gamma: pl.Tensor[[1, HIDDEN], pl.FP32],
    qkv: pl.Tensor[[Q_PROJECTED + 2 * HEAD_DIM, HIDDEN], pl.BF16],
    q_gamma: pl.Tensor[[1, HEAD_DIM], pl.FP32],
    k_gamma: pl.Tensor[[1, HEAD_DIM], pl.FP32],
    cos: pl.Tensor[[ROWS, ROTARY], pl.BF16], sin: pl.Tensor[[ROWS, ROTARY], pl.BF16],
    mask: pl.Tensor[[ROWS, MASK_COLS], pl.FP32],
    tables: pl.Tensor[[LANES, PAGES], pl.INT32],
    keys: pl.InOut[pl.Tensor[[POOL_BLOCKS, BLOCK_SIZE, HEAD_DIM], pl.BF16]],
    values: pl.InOut[pl.Tensor[[POOL_BLOCKS, BLOCK_SIZE, HEAD_DIM], pl.BF16]],
    o0: pl.Scalar[pl.INDEX], o1: pl.Scalar[pl.INDEX],
    o2: pl.Scalar[pl.INDEX], o3: pl.Scalar[pl.INDEX],
    o4: pl.Scalar[pl.INDEX], o5: pl.Scalar[pl.INDEX],
    o6: pl.Scalar[pl.INDEX], o7: pl.Scalar[pl.INDEX],
    w0: pl.Scalar[pl.INDEX], w1: pl.Scalar[pl.INDEX],
    w2: pl.Scalar[pl.INDEX], w3: pl.Scalar[pl.INDEX],
    w4: pl.Scalar[pl.INDEX], w5: pl.Scalar[pl.INDEX],
    w6: pl.Scalar[pl.INDEX], w7: pl.Scalar[pl.INDEX],
    PROJECT_WIDE: pl.constexpr, AR_TARGET_ATTENTION: pl.constexpr,
):
    pl.static_assert(PROJECT_WIDE and not AR_TARGET_ATTENTION, "native 4K attention only")
    normalized = pl.create_tensor([ROWS, HIDDEN], dtype=pl.BF16)
    normalized = mesh_norm_eight_inline(hidden, gamma, normalized, ROWS)
    norm_q = pl.create_tensor([ROWS, Q_WIDTH], dtype=pl.BF16)
    norm_k = pl.create_tensor([ROWS, HEAD_DIM], dtype=pl.BF16)
    q = pl.create_tensor([ROWS, Q_WIDTH], dtype=pl.BF16)
    k = pl.create_tensor([ROWS, HEAD_DIM], dtype=pl.BF16)
    v = pl.create_tensor([ROWS, HEAD_DIM], dtype=pl.BF16)
    gate = pl.create_tensor([ROWS, Q_WIDTH], dtype=pl.BF16)
    norm_q, norm_k, q, k, v, gate = project_qkv_packed_inline(
        normalized, qkv, q_gamma, k_gamma, cos, sin, norm_q, norm_k, q, k, v, gate, ROWS, True,
    )
    features = pl.create_tensor([ROWS, Q_WIDTH], dtype=pl.BF16)
    keys, values, features = attention_pair(q, k, v, gate, mask, tables, keys, values, features, o0, o1, w0, w1, 0)
    keys, values, features = attention_pair(q, k, v, gate, mask, tables, keys, values, features, o2, o3, w2, w3, 1)
    keys, values, features = attention_pair(q, k, v, gate, mask, tables, keys, values, features, o4, o5, w4, w5, 2)
    keys, values, features = attention_pair(q, k, v, gate, mask, tables, keys, values, features, o6, o7, w6, w7, 3)
    return keys, values, features
