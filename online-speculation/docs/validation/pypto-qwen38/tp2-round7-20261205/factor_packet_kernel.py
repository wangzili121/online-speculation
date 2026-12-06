"""Exact replay from a first GDN checkpoint and compact FP32 update factors."""

import pypto.language as pl

LAYERS = 4
SLOTS = 32
HEADS = 24
DIM = 128
ROWS = 256
FACTOR_STRIDE = SLOTS * LAYERS * HEADS * 8

@pl.jit.inline
def record_prefix(
    conv: pl.Tensor, qn: pl.Tensor, kn: pl.Tensor, log_decay: pl.Tensor, beta: pl.Tensor,
    counts: pl.Tensor, row_offsets: pl.Tensor, slots: pl.Tensor,
    states: pl.Tensor, snapshots: pl.Tensor, out: pl.Tensor,
    layer: pl.Scalar[pl.INT32], snapshot_mode: pl.Scalar[pl.INT32], resume_counts: pl.Tensor,
    checkpoint: pl.Tensor, factors: pl.Tensor, compact: pl.constexpr,
):
    batch = pl.tensor.dim(counts, 0)
    bank_rows = pl.tensor.dim(snapshots, 1) * LAYERS * 3072
    snapshot_rows = pl.reshape(snapshots, [4 * bank_rows, 128])
    state_rows = pl.reshape(states, [32 * LAYERS * 3072, 128])
    logical = batch * 24
    physical = pl.min(logical, 64)
    with pl.spmd(physical, name_hint="gdn_serial_prefix_resident_qkv"):
        for task in pl.range(pl.tile.get_block_idx(), logical, pl.tile.get_block_num()):
            sequence = task // 24
            head = task % 24
            count = pl.cast(pl.read(counts, [sequence]), pl.INDEX)
            if count > 0 and count <= 16:
                slot = pl.cast(pl.read(slots, [sequence]), pl.INDEX)
                offset = pl.cast(pl.read(row_offsets, [sequence]), pl.INDEX)
                resume = pl.cast(0, pl.INT32)
                if snapshot_mode > 0 and count <= 4:
                    resume = pl.read(resume_counts, [sequence])
                # Share the token data across the two V slices of this head.
                qk_col = head // 3 * 128
                source = offset
                source_count = count
                token_base = pl.cast(0, pl.INDEX)
                source = pl.min(offset, pl.tensor.dim(conv, 0) - 16)
                source_count = pl.cast(16, pl.INDEX)
                token_base = offset - source
                q_chunk = pl.load(qn, [source, qk_col], [16, 128], valid_shape=[source_count, 128], target_memory=pl.MemorySpace.Vec)
                k_chunk = pl.load(kn, [source, qk_col], [16, 128], valid_shape=[source_count, 128], target_memory=pl.MemorySpace.Vec)
                v_chunk = pl.load(conv, [source, 2048 + head * 128], [16, 128], valid_shape=[source_count, 128], target_memory=pl.MemorySpace.Vec)
                # The token loop only slices rows loaded above. Expose the
                # physical shape for tile views without initializing unused rows.
                q_tile = pl.tile.set_validshape(q_chunk, 16, 128)
                k_tile = pl.tile.set_validshape(k_chunk, 16, 128)
                v_tile = pl.tile.set_validshape(v_chunk, 16, 128)
                base_state = (slot * LAYERS + layer) * 3072 + head * 128
                reduce_scratch = pl.create_tile([64, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                for value_half in pl.range(2):
                    value_col = value_half * 64
                    state_row = base_state + value_col
                    snapshot_offset = (sequence * LAYERS + layer) * 3072 + head * 128 + value_col
                    factor_offset = (((sequence * LAYERS + layer) * 24 + head) * 2 + value_half) * 4
                    if resume > 0:
                        bank = pl.cast(resume - 1, pl.INDEX)
                        carried, = pl.yield_(pl.load(snapshot_rows, [bank * bank_rows + snapshot_offset, 0],
                                                     [64, 128], target_memory=pl.MemorySpace.Vec))
                    else:
                        carried, = pl.yield_(pl.load(state_rows, [state_row, 0], [64, 128], target_memory=pl.MemorySpace.Vec))
                    for token, (previous,) in pl.range(count, init_values=(carried,)):
                        row = offset + token
                        tile_row = token_base + token
                        query = pl.tile.slice(q_tile, [1, 128], [tile_row, 0])
                        key = pl.tile.slice(k_tile, [1, 128], [tile_row, 0])
                        value = pl.cast(pl.tile.slice(v_tile, [1, 64], [tile_row, value_col]), pl.FP32)
                        gate = pl.read(log_decay, [row, head])
                        beta_value = pl.read(beta, [row, head])
                        decay = pl.exp(pl.mul(pl.tile.full([1, 128], dtype=pl.FP32, value=1.0), gate))
                        decayed = pl.col_expand_mul(previous, decay)
                        remembered = pl.row_sum(pl.col_expand_mul(decayed, key), reduce_scratch)
                        delta = pl.mul(pl.sub(pl.tile.reshape(value, [64, 1]), remembered), beta_value)
                        delta_broadcast = pl.row_expand_mul(pl.tile.full([64, 128], dtype=pl.FP32, value=1.0), delta)
                        updated = pl.add(decayed, pl.col_expand_mul(delta_broadcast, key))
                        result = pl.tile.reshape(pl.row_sum(pl.col_expand_mul(updated, query), reduce_scratch), [1, 64])
                        pl.store(pl.cast(result, pl.BF16, mode="rint"), [row, head * 128 + value_col], out)
                        if token + 1 < count:
                            if compact:
                                if token == 0:
                                    pl.store(updated, [snapshot_offset, 0], checkpoint)
                                else:
                                    tape_row = (token - 1) * FACTOR_STRIDE + factor_offset
                                    packet = pl.tile.full([2, DIM], dtype=pl.FP32, value=0.0)
                                    packet = pl.tile.assemble(packet, decay, [0, 0])
                                    packet = pl.tile.assemble(packet, key, [1, 0])
                                    pl.store(packet, [tape_row, 0], factors)
                                    pl.store(pl.tile.reshape(delta, [1, 64]), [tape_row + 2, 0], factors)
                            else:
                                pl.store(updated, [token * (bank_rows // 2) + snapshot_offset, 0], snapshot_rows)
                        final_state, = pl.yield_(updated)
                    pl.store(final_state, [state_row, 0], state_rows)




@pl.jit.inline
def restore(state: pl.Tensor, snapshots: pl.Tensor, checkpoint: pl.Tensor, factors: pl.Tensor,
            counts: pl.Tensor, slots: pl.Tensor, accepted: pl.Tensor, compact: pl.constexpr):
    state_rows = pl.reshape(state, [SLOTS * LAYERS * HEADS * DIM, DIM])
    full_rows = pl.reshape(snapshots, [8 * SLOTS * LAYERS * HEADS * DIM, DIM])
    state_stride = SLOTS * LAYERS * HEADS * DIM
    with pl.spmd(64, name_hint="restore_compact_prefix"):
        for item in pl.range(pl.tile.get_block_idx(), SLOTS * LAYERS * HEADS * 2, 64):
            sequence = item // (LAYERS * HEADS * 2)
            layer = item // (HEADS * 2) % LAYERS
            head = item // 2 % HEADS
            part = item % 2
            kept = pl.read(accepted, [sequence])
            count = pl.read(counts, [sequence])
            if kept > 0 and kept < count:
                physical_slot = pl.read(slots, [sequence])
                src = ((sequence * LAYERS + layer) * HEADS + head) * DIM + part * 64
                dst = ((physical_slot * LAYERS + layer) * HEADS + head) * DIM + part * 64
                if compact:
                    initial = pl.load(checkpoint, [src, 0], [64, DIM], target_memory=pl.MemorySpace.Vec)
                    for step, (carried,) in pl.range(kept - 1, init_values=(initial,)):
                        row = step * FACTOR_STRIDE + (((sequence * LAYERS + layer) * HEADS + head) * 2 + part) * 4
                        packet = pl.load(factors, [row, 0], [4, DIM], target_memory=pl.MemorySpace.Vec)
                        decay = pl.tile.slice(packet, [1, DIM], [0, 0])
                        key = pl.tile.slice(packet, [1, DIM], [1, 0])
                        delta = pl.tile.slice(packet, [1, 64], [2, 0])
                        outer = pl.row_expand_mul(pl.tile.full([64, DIM], dtype=pl.FP32, value=1.0),
                                                  pl.tile.reshape(delta, [64, 1]))
                        next_state, = pl.yield_(pl.add(pl.col_expand_mul(carried, decay),
                                                     pl.col_expand_mul(outer, key)))
                    pl.store(next_state, [dst, 0], state_rows)
                else:
                    selected = pl.load(full_rows, [(kept - 1) * state_stride + src, 0], [64, DIM],
                                       target_memory=pl.MemorySpace.Vec)
                    pl.store(selected, [dst, 0], state_rows)
