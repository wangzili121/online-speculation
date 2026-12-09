"""Tree KV staging and accepted-path cache writes for native paged GQA."""

import pypto.language as pl

from serving.model import POOL, TABLE
from ubtree_copy_state import copy_state_rows


@pl.jit.inline
def save_tree_nodes(
    k: pl.Tensor, qkv: pl.Tensor, key_pool: pl.Tensor, value_pool: pl.Tensor,
    scratch: pl.Scalar[pl.INT32], count: pl.Scalar[pl.INT32], layer: pl.Scalar[pl.INT32],
):
    pool = pl.tensor.dim(key_pool, 2)
    keys = pl.reshape(key_pool, [34 * pool * 128, 256])
    values = pl.reshape(value_pool, [34 * pool * 128, 256])
    with pl.spmd(4, name_hint="ddtree_save_unique_node_kv"):
        task = pl.tile.get_block_idx()
        head = task // 2
        row = task % 2 * 16
        if row < count:
            length = pl.min(16, count - row)
            dst = ((layer * 2 + head) * pool + scratch) * 128 + row
            kt = pl.load(k, [row, head * 256], [16, 256],
                         valid_shape=[length, 256], target_memory=pl.MemorySpace.Vec)
            vt = pl.load(qkv, [row, 6656 + head * 256], [16, 256],
                         valid_shape=[length, 256], target_memory=pl.MemorySpace.Vec)
            pl.store(kt, [dst, 0], keys)
            pl.store(vt, [dst, 0], values)


@pl.jit.inline
def pack_tree_decode(
    q: pl.Tensor, gate: pl.Tensor, k: pl.Tensor, qkv: pl.Tensor, ancestors: pl.Tensor,
    positions: pl.Tensor, key_pool: pl.Tensor, value_pool: pl.Tensor,
    qpacked: pl.Tensor, gpacked: pl.Tensor, ktail: pl.Tensor, vtail: pl.Tensor,
    anchor: pl.Scalar[pl.INT32], source: pl.Scalar[pl.INT32],
    count: pl.Scalar[pl.INT32], layer: pl.Scalar[pl.INT32],
):
    """Build the native decode operand in sequence order without writing a private page."""
    pool = pl.tensor.dim(key_pool, 2)
    keys = pl.reshape(key_pool, [34 * pool * 128, 256])
    values = pl.reshape(value_pool, [34 * pool * 128, 256])
    partial = anchor % 128
    with pl.spmd(64, name_hint="ddtree_stage_native_attention_tail"):
        task = pl.tile.get_block_idx()
        node = task // 2
        head = task % 2
        if node < count:
            query = pl.load(q, [node, head * 1536], [1, 1536], target_memory=pl.MemorySpace.Vec)
            gate_row = pl.load(gate, [node, head * 1536], [1, 1536], target_memory=pl.MemorySpace.Vec)
            pl.store(pl.tile.reshape(query, [6, 256]), [task * 32, 0], qpacked)
            pl.store(pl.tile.reshape(gate_row, [6, 256]), [task * 32, 0], gpacked)
            pad_q = pl.tile.full([10, 256], dtype=pl.BF16, value=0.0)
            pl.store(pad_q, [task * 32 + 6, 0], qpacked)
            pl.store(pad_q, [task * 32 + 6, 0], gpacked)
            source_row = ((layer * 2 + head) * pool + source) * 128
            for slab in pl.range(8):
                row = slab * 16
                length = pl.max(0, pl.min(16, partial - row))
                # Each worker owns this node and head's temporary tile.
                if length > 0:
                    kh = pl.load(keys, [source_row + row, 0], [16, 256],
                                 valid_shape=[length, 256], target_memory=pl.MemorySpace.Vec)
                    vh = pl.load(values, [source_row + row, 0], [16, 256],
                                 valid_shape=[length, 256], target_memory=pl.MemorySpace.Vec)
                    kpad = pl.tile.fillpad_expand(kh, [16, 256], pad_value=0)
                    vpad = pl.tile.fillpad_expand(vh, [16, 256], pad_value=0)
                    pl.store(kpad, [task * 128 + row, 0], ktail)
                    pl.store(vpad, [task * 128 + row, 0], vtail)
                else:
                    zeros = pl.tile.full([16, 256], dtype=pl.BF16, value=0.0)
                    pl.store(zeros, [task * 128 + row, 0], ktail)
                    pl.store(zeros, [task * 128 + row, 0], vtail)
            depth = pl.read(positions, [node]) - anchor + 1
            for index in pl.range(depth):
                ancestor = pl.read(ancestors, [node, index])
                key = pl.load(k, [ancestor, head * 256], [1, 256], target_memory=pl.MemorySpace.Vec)
                value = pl.load(qkv, [ancestor, 6656 + head * 256], [1, 256],
                                target_memory=pl.MemorySpace.Vec)
                pl.store(key, [task * 128 + partial + index, 0], ktail)
                pl.store(value, [task * 128 + partial + index, 0], vtail)


@pl.jit
def commit_tree_page(
    accepted: pl.Tensor[[32], pl.INT32], tables: pl.Tensor[[32, TABLE], pl.INT32],
    conv: pl.InOut[pl.Tensor[[32, 48, 4, 5120], pl.BF16]],
    gdn: pl.InOut[pl.Tensor[[32, 48, 24, 128, 128], pl.FP32]],
    key_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    value_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    anchor: pl.Scalar[pl.INT32], scratch: pl.Scalar[pl.INT32], count: pl.Scalar[pl.INT32],
    winner: pl.Scalar[pl.INT32],
):
    pool = pl.tensor.dim(key_pool, 2)
    keys = pl.reshape(key_pool, [34 * pool * 128, 256])
    values = pl.reshape(value_pool, [34 * pool * 128, 256])
    page = pl.read(tables, [0, anchor // 128])
    with pl.spmd(32, name_hint="ddtree_commit_accepted_kv"):
        layer_head = pl.tile.get_block_idx()
        source = (layer_head * pool + scratch) * 128
        destination = (layer_head * pool + page) * 128 + anchor % 128
        for i in pl.range(count):
            node = pl.read(accepted, [i])
            key = pl.load(keys, [source + node, 0], [1, 256], target_memory=pl.MemorySpace.Vec)
            value = pl.load(values, [source + node, 0], [1, 256], target_memory=pl.MemorySpace.Vec)
            pl.store(key, [destination + i, 0], keys)
            pl.store(value, [destination + i, 0], values)
    if winner > 0:
        copy_state_rows(winner, 0, conv, gdn)


@pl.jit.host
def commit_tree_host(
    accepted: pl.Tensor[[2, 32], pl.INT32],
    tables: pl.Tensor[[2, 32, TABLE], pl.INT32],
    conv: pl.InOut[pl.Tensor[[2, 32, 48, 4, 5120], pl.BF16]],
    gdn: pl.InOut[pl.Tensor[[2, 32, 48, 24, 128, 128], pl.FP32]],
    keys: pl.InOut[pl.Tensor[[2, 17, 2, POOL, 128, 256], pl.BF16]],
    values: pl.InOut[pl.Tensor[[2, 17, 2, POOL, 128, 256], pl.BF16]],
    anchor: pl.Scalar[pl.INT32], scratch: pl.Scalar[pl.INT32], count: pl.Scalar[pl.INT32],
    winner: pl.Scalar[pl.INT32],
):
    for rank in pl.range(2):
        commit_tree_page(accepted[rank], tables[rank], conv[rank], gdn[rank], keys[rank], values[rank],
                         anchor, scratch, count, winner, device=rank)
