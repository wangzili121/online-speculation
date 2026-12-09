"""Reduce the full vocabulary on device before transferring candidate panels."""

import numpy as np
import pypto.language as pl

from ubtree_topk import PANEL, PANELS, ROWS, VOCAB

SHORTLIST = 31
# Keep the metadata row stride aligned to an AIV transfer boundary.
PANEL_CHOICES = 32


@pl.jit
def panel_moments(logits: pl.Tensor[[ROWS, VOCAB], pl.BF16],
                  stats: pl.Out[pl.Tensor[[PANELS, 2 * ROWS], pl.FP32]]):
    with pl.spmd(64, name_hint="ddtree_panel_moments"):
        for panel in pl.range(pl.tile.get_block_idx(), PANELS, 64):
            x = pl.cast(pl.load(logits, [0, panel * PANEL], [ROWS, PANEL]), pl.FP32)
            scratch = pl.tile.create([ROWS, PANEL], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
            peak = pl.tile.row_max(x, scratch)
            centered = pl.tile.row_expand_sub(x, peak)
            mass = pl.tile.row_sum(pl.exp(centered), scratch)
            pl.store(pl.tile.reshape(peak, [1, ROWS]), [panel, 0], stats)
            pl.store(pl.tile.reshape(mass, [1, ROWS]), [panel, ROWS], stats)


@pl.jit
def gather_panels(logits: pl.Tensor[[ROWS, VOCAB], pl.BF16],
                  panels: pl.Tensor[[ROWS, PANEL_CHOICES], pl.INT32], active: pl.Scalar[pl.INT32],
                  selected: pl.Out[pl.Tensor[[ROWS, PANEL_CHOICES * PANEL], pl.BF16]]):
    with pl.spmd(64, name_hint="ddtree_gather_candidate_panels"):
        for task in pl.range(pl.tile.get_block_idx(), active * PANEL_CHOICES, 64):
            row, index = task // PANEL_CHOICES, task % PANEL_CHOICES
            panel = pl.read(panels, [row, index])
            values = pl.load(logits, [row, panel * PANEL], [1, PANEL], target_memory=pl.MemorySpace.Vec)
            pl.store(values, [row, index * PANEL], selected)


@pl.jit.host
def panel_moments_host(logits: pl.Tensor[[2, ROWS, VOCAB], pl.BF16],
                       stats: pl.Out[pl.Tensor[[2, PANELS, 2 * ROWS], pl.FP32]]):
    for rank in pl.range(2):
        panel_moments(logits[rank], stats[rank], device=rank)


@pl.jit.host
def gather_panels_host(logits: pl.Tensor[[2, ROWS, VOCAB], pl.BF16],
                       panels: pl.Tensor[[2, ROWS, PANEL_CHOICES], pl.INT32],
                       active: pl.Scalar[pl.INT32],
                       selected: pl.Out[pl.Tensor[[2, ROWS, PANEL_CHOICES * PANEL], pl.BF16]]):
    for rank in pl.range(2):
        gather_panels(logits[rank], panels[rank], active, selected[rank], device=rank)


def select_panels(stats, count):
    peaks = stats[:, :, :count].transpose(0, 2, 1)
    masses = stats[:, :, ROWS:ROWS + count].transpose(0, 2, 1)
    # Each omitted panel has at least 32 candidates ranked at or above its
    # maximum. Stable ordering also keeps the lowest IDs when scores tie.
    panels = np.argsort(-peaks, axis=-1, kind="stable")[:, :, :PANEL_CHOICES].astype(np.int32)
    peak = peaks.max(axis=(0, 2))
    with np.errstate(invalid="ignore"):
        total = (np.exp(peaks - peak[None, :, None]) * masses).sum(axis=(0, 2))
    if not np.all(np.isfinite(total)) or np.any(total <= 0):
        raise RuntimeError("Draft vocabulary contains invalid panel probabilities")
    return panels, peak + np.log(total)


def normalized_shortlist(panels, logits, normalizer):
    count = logits.shape[1]
    logits = logits.transpose(1, 0, 2).reshape(count, -1)
    base = panels.transpose(1, 0, 2) * PANEL + np.arange(2, dtype=np.int32)[None, :, None] * VOCAB
    ids = (base[:, :, :, None] + np.arange(PANEL, dtype=np.int32)).reshape(count, -1)
    # Tie break by token ID, matching the greedy model's packed decision.
    order = np.lexsort((ids, -logits), axis=-1)[:, :SHORTLIST]
    return (np.take_along_axis(ids, order, axis=1).tolist(),
            (np.take_along_axis(logits, order, axis=1) - normalizer[:, None]).tolist())
