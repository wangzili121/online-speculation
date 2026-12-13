"""Native M128 greedy vocabulary projection and rank-local shortlist."""
import pypto.language as pl

from ..model import linear_K_TILE as K, linear_OUTPUT_TILE as N
from ..tp4_greedy import LEAF, LEAVES, PACK, VOCAB
from ..tp_layout import HIDDEN_SIZE
from .narrow8_abi import CHUNK, LANES, LOGITS_STUB_COLUMNS, ROWS
from ..tp4_shape import mesh_norm_inline
from .narrow8_shortlist import collapse_active_leaves
PANELS = VOCAB // N
PANELS_PER_LEAF = LEAF // N
AIV_ROWS = ROWS // 2
ROW_TILE = 16
LIMIT = 3.4e38
NO_PANEL_ID = float(N)
assert VOCAB == PANELS * N == LEAVES * LEAF and LEAF == PANELS_PER_LEAF * N


@pl.jit.inline
def fused_leaves(
    hidden: pl.Tensor[[ROWS, HIDDEN_SIZE], pl.BF16],
    weight: pl.Tensor[[VOCAB, HIDDEN_SIZE], pl.BF16],
    leaves: pl.Out[pl.Tensor[[LANES, CHUNK * LEAVES, PACK], pl.FP32]],
):
    panel_scores = pl.create_tensor([PANELS, ROWS], dtype=pl.FP32)
    panel_ids = pl.create_tensor([PANELS, ROWS], dtype=pl.FP32)
    panel_flags = pl.create_tensor([PANELS, ROWS], dtype=pl.FP32)
    with pl.spmd(PANELS, name_hint="m128_vocab_panel",
                 optimizations=[pl.cross_core_slot(slot_num=1)]) as panels_done:
        panel = pl.tile.get_block_idx()
        out_column = panel * N
        acc = pl.tile.create([ROWS, N], pl.FP32, target_memory=pl.Mem.Acc)
        for chunk in pl.pipeline(0, HIDDEN_SIZE // K, stage=2):
            start = chunk * K
            lhs = pl.tile.load(hidden, [0, start], [ROWS, K], target_memory=pl.Mem.Mat)
            rhs = pl.tile.load(weight, [out_column, start], [N, K], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul_acc(acc, lhs, pl.tile.transpose_view(rhs), init_cond=chunk == 0)
        for aiv in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
            rounded = pl.tile.cast(pl.aiv_shard(acc), pl.BF16, mode="rint")
            for group in pl.range(AIV_ROWS // ROW_TILE):
                value = pl.tile.slice(rounded, [ROW_TILE, N], [group * ROW_TILE, 0])
                scores = pl.tile.cast(value, pl.FP32)
                zero = pl.tile.full([ROW_TILE, N], pl.FP32, value=0.0)
                scratch = pl.tile.create([ROW_TILE, N], pl.FP32, target_memory=pl.Mem.Vec)
                valid = pl.tile.cmps(pl.tile.abs(scores), LIMIT, cmp_type=3)
                bad = pl.tile.row_max(pl.tile.select(valid, zero, 1.0), scratch)
                clean = pl.tile.select(valid, scores, -LIMIT)
                best = pl.tile.row_max(clean, scratch)
                tied = pl.tile.cmp(clean, pl.tile.row_expand_add(zero, best), cmp_type=0)
                ramp = pl.tile.cast(pl.tile.arange(0, [1, N], dtype=pl.INT32), pl.FP32)
                ids = pl.tile.col_expand_add(zero, ramp)
                winner = pl.tile.row_min(pl.tile.select(tied, ids, NO_PANEL_ID), scratch)
                start = aiv * AIV_ROWS + group * ROW_TILE
                pl.tile.store(pl.tile.reshape(best, [1, ROW_TILE]), [panel, start], panel_scores)
                pl.tile.store(pl.tile.reshape(winner, [1, ROW_TILE]), [panel, start], panel_ids)
                pl.tile.store(pl.tile.reshape(bad, [1, ROW_TILE]), [panel, start], panel_flags)

    flat = pl.reshape(leaves, [ROWS * LEAVES, PACK])
    with pl.spmd(LEAVES * (ROWS // ROW_TILE), name_hint="m128_vocab_merge_panel", deps=[panels_done]):
        task = pl.tile.get_block_idx()
        leaf = task % LEAVES
        first_row = task // LEAVES * ROW_TILE
        first_panel = leaf * PANELS_PER_LEAF
        leaf_best = pl.tile.load(panel_scores, [first_panel, first_row], [1, ROW_TILE])
        leaf_winner = pl.tile.load(panel_ids, [first_panel, first_row], [1, ROW_TILE])
        leaf_bad = pl.tile.load(panel_flags, [first_panel, first_row], [1, ROW_TILE])
        shift = pl.tile.full([1, ROW_TILE], pl.FP32, value=NO_PANEL_ID)
        for later in pl.unroll(PANELS_PER_LEAF - 1):
            leaf_panel = first_panel + 1 + later
            score = pl.tile.load(panel_scores, [leaf_panel, first_row], [1, ROW_TILE])
            idx = pl.tile.add(pl.tile.load(panel_ids, [leaf_panel, first_row], [1, ROW_TILE]), shift)
            flags = pl.tile.load(panel_flags, [leaf_panel, first_row], [1, ROW_TILE])
            improves = pl.tile.cmp(score, leaf_best, cmp_type=4)
            leaf_winner = pl.tile.select(improves, idx, leaf_winner)
            leaf_best = pl.tile.select(improves, score, leaf_best)
            leaf_bad = pl.maximum(leaf_bad, flags)
            shift = pl.tile.add(shift, NO_PANEL_ID)
        for row in pl.range(ROW_TILE):
            record = pl.tile.full([1, PACK], pl.FP32, value=0.0)
            pl.tile.write(record, [0, 0], pl.tile.read(leaf_best, [0, row]))
            pl.tile.write(record, [0, 1], pl.tile.read(leaf_winner, [0, row]))
            pl.tile.write(record, [0, 2], pl.tile.read(leaf_bad, [0, row]))
            flat = pl.tile.store(record, [(first_row + row) * LEAVES + leaf, 0], flat)
    return pl.reshape(flat, [LANES, CHUNK * LEAVES, PACK])


@pl.jit.inline
def select_eight_fused_vocab(
    hidden: pl.Tensor[[ROWS, HIDDEN_SIZE], pl.BF16],
    final_gamma: pl.Tensor[[1, HIDDEN_SIZE], pl.FP32],
    weight: pl.Tensor[[VOCAB, HIDDEN_SIZE], pl.BF16],
    unused_logits: pl.Out[pl.Tensor[[LANES, CHUNK, LOGITS_STUB_COLUMNS], pl.BF16]],
    result: pl.Out[pl.Tensor[[LANES, CHUNK, PACK], pl.FP32]],
    w0: pl.Scalar[pl.INDEX], w1: pl.Scalar[pl.INDEX],
    w2: pl.Scalar[pl.INDEX], w3: pl.Scalar[pl.INDEX],
    w4: pl.Scalar[pl.INDEX], w5: pl.Scalar[pl.INDEX],
    w6: pl.Scalar[pl.INDEX], w7: pl.Scalar[pl.INDEX],
    PACKED_VOCAB: pl.constexpr,
):
    pl.static_assert(PACKED_VOCAB, "Fused M128 vocabulary requires packed projection")
    normalized = pl.create_tensor([ROWS, HIDDEN_SIZE], dtype=pl.BF16)
    normalized = mesh_norm_inline(hidden, final_gamma, normalized, ROWS)
    leaves = pl.create_tensor([LANES, CHUNK * LEAVES, PACK], dtype=pl.FP32)
    leaves = fused_leaves(normalized, weight, leaves)
    result = collapse_active_leaves(leaves, result, w0, w1, w2, w3, w4, w5, w6, w7)
    return result
