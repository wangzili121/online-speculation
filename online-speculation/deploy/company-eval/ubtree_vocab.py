"""One-pass DDTree shortlist with full-vocabulary normalization."""

import numpy as np
import pypto.language as pl

from ubtree_topk import ROWS, VOCAB

SEGMENT = 2048
SEGMENTS = (VOCAB + SEGMENT - 1) // SEGMENT
CANDIDATES = 32
SHORTLIST = CANDIDATES - 1
ORDER_BIAS = 32768
KEY_BASE = 0x3F800000


@pl.jit
def segment_candidates(
    logits: pl.Tensor[[ROWS, VOCAB], pl.BF16], active: pl.Scalar[pl.INT32],
    candidates: pl.Out[pl.Tensor[[ROWS, SEGMENTS, CANDIDATES], pl.INT32]],
    moments: pl.Out[pl.Tensor[[ROWS, SEGMENTS, 16], pl.FP32]],
    normalize: pl.constexpr = True,
):
    pairs = pl.reshape(candidates, [ROWS * SEGMENTS, CANDIDATES])
    stats = pl.reshape(moments, [ROWS * SEGMENTS, 16])
    with pl.spmd(64, name_hint="ddtree_segment_top32_and_lse"):
        for task in pl.range(pl.tile.get_block_idx(), active * SEGMENTS, 64):
            row = task // SEGMENTS
            first = (task % SEGMENTS) * SEGMENT
            valid = pl.min(SEGMENT, VOCAB - first)
            tile = pl.load(logits, [row, first], [1, SEGMENT],
                           valid_shape=[1, valid], target_memory=pl.MemorySpace.Vec)
            x = pl.cast(pl.tile.fillpad_expand(tile, [1, SEGMENT], pad_value=pl.PadValue.min), pl.FP32)
            offset = pl.tile.arange(0, [1, SEGMENT], dtype=pl.INT32)
            in_range = pl.tile.cmps(pl.cast(offset, pl.FP32), pl.cast(pl.cast(valid, pl.INT32), pl.FP32), cmp_type=2)
            if normalize:
                parts = pl.tile.reshape(x, [8, SEGMENT // 8])
                scratch = pl.tile.create([8, SEGMENT // 8], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                peaks = pl.tile.row_max(parts, scratch)
                delta = pl.tile.row_expand_sub(parts, peaks)
                mask = pl.tile.cmps(pl.tile.reshape(pl.cast(offset, pl.FP32), [8, SEGMENT // 8]),
                                    pl.cast(pl.cast(valid, pl.INT32), pl.FP32), cmp_type=2)
                masses = pl.tile.row_sum(pl.tile.select(mask, pl.exp(delta), 0.0), scratch)
                pl.store(pl.tile.reshape(peaks, [1, 8]), [task, 0], stats)
                pl.store(pl.tile.reshape(masses, [1, 8]), [task, 8], stats)

            # Every BF16 logit has zeroes in the low 16 bits of its FP32
            # representation. Turn those bits into a monotone integer code,
            # then pack the reverse token offset for a deterministic tie break.
            raw = pl.tile.reinterpret_view(x, pl.INT32)
            bf16_bits = pl.mul(pl.cast(raw, pl.FP32), 1.0 / 65536)
            ordered = pl.tile.select(pl.tile.cmps(bf16_bits, 0.0, cmp_type=5),
                                     bf16_bits, pl.sub(pl.neg(bf16_bits), ORDER_BIAS))
            score = pl.add(pl.cast(ordered, pl.INT32), ORDER_BIAS)
            key = pl.add(pl.mul(score, SEGMENT), pl.add(pl.neg(offset), SEGMENT - 1))
            key = pl.tile.select(in_range, pl.add(key, KEY_BASE), KEY_BASE)
            sortable = pl.tile.reinterpret_view(key, pl.FP32)
            index = pl.tile.reinterpret_view(pl.mul(offset, 2), pl.UINT32)
            sorted_runs = pl.tile.sort32(sortable, index)
            by_128 = pl.tile.mrgsort(sorted_runs, block_len=64)
            by_512 = pl.tile.mrgsort(by_128, block_len=256)
            by_2048 = pl.tile.mrgsort(by_512, block_len=1024)
            top_pairs = pl.tile.slice(by_2048, [1, 2 * CANDIDATES], [0, 0])
            top_keys = pl.tile.gather_mask(top_pairs, mask_pattern=pl.tile.MaskPattern.P0101,
                                           output_dtype=pl.INT32)
            pl.store(top_keys, [task, 0], pairs)


@pl.jit.host
def segment_candidates_host(
    logits: pl.Tensor[[2, ROWS, VOCAB], pl.BF16], active: pl.Scalar[pl.INT32],
    candidates: pl.Out[pl.Tensor[[2, ROWS, SEGMENTS, CANDIDATES], pl.INT32]],
    moments: pl.Out[pl.Tensor[[2, ROWS, SEGMENTS, 16], pl.FP32]],
    normalize: pl.constexpr = True,
):
    for rank in pl.range(2):
        segment_candidates(logits[rank], active, candidates[rank], moments[rank], normalize, device=rank)


def merge_segment_candidates(keys, moments, count, *, limit=SHORTLIST):
    raw = keys[:, :count, :, :limit].transpose(1, 0, 2, 3) - KEY_BASE
    score = raw // SEGMENT
    segment_offsets = np.arange(SEGMENTS, dtype=np.int32)[None, None, :, None] * SEGMENT
    rank_offsets = np.arange(2, dtype=np.int32)[None, :, None, None] * VOCAB
    ids = (segment_offsets + rank_offsets + (SEGMENT - 1 - raw % SEGMENT)).reshape(count, -1)
    score = score.reshape(count, -1)
    # Global keys are unique. Use partial selection, then order just the winners.
    key = score.astype(np.int64) * (2 * VOCAB) - ids
    selected = np.argpartition(key, -limit, axis=1)[:, -limit:]
    order = np.argsort(-np.take_along_axis(key, selected, axis=1), axis=1)
    top = np.take_along_axis(selected, order, axis=1)
    top_ids = np.take_along_axis(ids, top, axis=1)
    ordered = np.take_along_axis(score, top, axis=1) - ORDER_BIAS
    bfloat = np.where(ordered >= 0, ordered, ORDER_BIAS - ordered).astype(np.uint32)
    values = (bfloat << 16).view(np.float32)
    if moments is not None:
        stats = moments[:, :count]
        peaks, masses = stats[..., :8], stats[..., 8:]
        peak = peaks.max(axis=(0, 2, 3))
        with np.errstate(invalid="ignore"):
            mass = (np.exp(peaks - peak[None, :, None, None]) * masses).sum(axis=(0, 2, 3))
        if not np.all(np.isfinite(mass)) or np.any(mass <= 0):
            raise RuntimeError("Draft vocabulary contains invalid segment probabilities")
        values -= (peak + np.log(mass))[:, None]
    return top_ids.tolist(), values.tolist()
