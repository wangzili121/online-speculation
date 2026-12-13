"""Greedy rank-local shortlist, with one entry per real token row."""

from __future__ import annotations

import pypto.language as pl

from ..tp4_greedy import LEAF, LEAVES, PACK, VOCAB
from .narrow8_abi import CHUNK, LANES, ROWS

BODY = LEAVES - 1
NO_TOKEN = float(VOCAB)
LEAF_F = float(LEAF)
LAST_OFFSET = float(BODY * LEAF)


@pl.jit.inline
def collapse_leaf_row(
    leaves: pl.Tensor[[ROWS * LEAVES, PACK], pl.FP32],
    result: pl.Out[pl.Tensor[[ROWS, PACK], pl.FP32]],
    row: pl.Scalar[pl.INDEX],
):
    base = row * LEAVES
    block = pl.tile.reshape(pl.load(leaves, [base, 0], [BODY, PACK]), [1, BODY * PACK])
    leaves_idx = pl.tile.minimums(pl.tile.arange(0, [1, 128], dtype=pl.INT32), BODY - 1)
    offsets = pl.tile.muls(leaves_idx, PACK)
    gather = pl.tile.create([1, 128], dtype=pl.INT32)
    scores = pl.tile.gather(block, offsets, gather)
    ids = pl.tile.gather(block, pl.tile.add(offsets, 1), gather)
    flags = pl.tile.gather(block, pl.tile.add(offsets, 2), gather)
    scratch = pl.tile.create([8, 16], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
    score_maxima = pl.tile.row_max(pl.tile.reshape(scores, [8, 16]), scratch)
    bad_maxima = pl.tile.row_max(pl.tile.reshape(flags, [8, 16]), scratch)
    best = pl.tile.read(score_maxima, [0, 0])
    nonfinite = pl.tile.read(bad_maxima, [0, 0])
    for group in pl.range(1, 8):
        current_score = pl.tile.read(score_maxima, [group, 0])
        if current_score > best:
            best = current_score
        if pl.tile.read(bad_maxima, [group, 0]) > nonfinite:
            nonfinite = 1.0
    absolute = pl.tile.muls(pl.tile.cast(leaves_idx, pl.FP32), LEAF_F)
    token_ids = pl.tile.add(absolute, ids)
    ties = pl.tile.select(pl.tile.cmps(scores, best, cmp_type=0), token_ids, NO_TOKEN)
    minima = pl.tile.row_min(pl.tile.reshape(ties, [8, 16]), scratch)
    token = pl.tile.read(minima, [0, 0])
    for group in pl.range(1, 8):
        current_id = pl.tile.read(minima, [group, 0])
        if current_id < token:
            token = current_id
    last = pl.load(leaves, [base + BODY, 0], [1, PACK])
    last_score = pl.tile.read(last, [0, 0])
    if last_score > best:
        best = last_score
        token = pl.tile.read(last, [0, 1]) + LAST_OFFSET
    if pl.tile.read(last, [0, 2]) > nonfinite:
        nonfinite = 1.0
    output = pl.tile.full([1, PACK], pl.FP32, 0.0)
    pl.tile.write(output, [0, 0], best)
    pl.tile.write(output, [0, 1], token)
    pl.tile.write(output, [0, 2], nonfinite)
    result = pl.store(output, [row, 0], result)
    return result


@pl.jit.inline
def collapse_active_leaves(
    leaves: pl.Tensor[[LANES, CHUNK * LEAVES, PACK], pl.FP32],
    result: pl.Out[pl.Tensor[[LANES, CHUNK, PACK], pl.FP32]],
    select_0: pl.Scalar[pl.INDEX],
    select_1: pl.Scalar[pl.INDEX],
    select_2: pl.Scalar[pl.INDEX],
    select_3: pl.Scalar[pl.INDEX],
    select_4: pl.Scalar[pl.INDEX],
    select_5: pl.Scalar[pl.INDEX],
    select_6: pl.Scalar[pl.INDEX],
    select_7: pl.Scalar[pl.INDEX],
):
    source = pl.reshape(leaves, [ROWS * LEAVES, PACK])
    output = pl.reshape(result, [ROWS, PACK])
    with pl.spmd(ROWS, name_hint="orthrus_merge_real_leaf_rows"):
        row = pl.tile.get_block_idx()
        lane = row // CHUNK
        width = select_0
        if lane == 1:
            width = select_1
        if lane == 2:
            width = select_2
        if lane == 3:
            width = select_3
        if lane == 4:
            width = select_4
        if lane == 5:
            width = select_5
        if lane == 6:
            width = select_6
        if lane == 7:
            width = select_7
        if row % CHUNK < width:
            output = collapse_leaf_row(source, output, row)
    return pl.reshape(output, [LANES, CHUNK, PACK])
