"""Exact shortlist from rank-local panel maxima and selected vocabulary tiles."""

import pypto.language as pl

VOCAB = 124160
ROWS = 16
PANEL = 128
PANELS = VOCAB // PANEL
TOP = 8


@pl.jit
def vocab_panel_max(logits: pl.Tensor[[ROWS, VOCAB], pl.BF16],
                    maxima: pl.Out[pl.Tensor[[PANELS, ROWS], pl.FP32]]):
    with pl.spmd(64, name_hint="ubtree_vocab_panel_max"):
        for panel in pl.range(pl.tile.get_block_idx(), PANELS, 64):
            values = pl.cast(pl.load(logits, [0, panel * PANEL], [ROWS, PANEL]), pl.FP32)
            scratch = pl.tile.create([ROWS, PANEL], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
            maximum = pl.tile.row_max(values, scratch)
            pl.store(pl.tile.reshape(maximum, [1, ROWS]), [panel, 0], maxima)
    return maxima


@pl.jit
def vocab_gather_panels(logits: pl.Tensor[[ROWS, VOCAB], pl.BF16],
                       panels: pl.Tensor[[ROWS, TOP], pl.INT32], active: pl.Scalar[pl.INT32],
                       selected: pl.Out[pl.Tensor[[ROWS, TOP * PANEL], pl.BF16]]):
    with pl.spmd(64, name_hint="ubtree_vocab_gather_panels"):
        for task in pl.range(pl.tile.get_block_idx(), active * TOP, 64):
            row, choice = task // TOP, task % TOP
            panel = pl.read(panels, [row, choice])
            values = pl.load(logits, [row, panel * PANEL], [1, PANEL])
            pl.store(values, [row, choice * PANEL], selected)
    return selected


@pl.jit.host
def vocab_panel_max_host(logits: pl.Tensor[[2, ROWS, VOCAB], pl.BF16],
                         maxima: pl.Out[pl.Tensor[[2, PANELS, ROWS], pl.FP32]]):
    for rank in pl.range(2):
        vocab_panel_max(logits[rank], maxima[rank], device=rank)


@pl.jit.host
def vocab_gather_panels_host(logits: pl.Tensor[[2, ROWS, VOCAB], pl.BF16],
                            panels: pl.Tensor[[2, ROWS, TOP], pl.INT32], active: pl.Scalar[pl.INT32],
                            selected: pl.Out[pl.Tensor[[2, ROWS, TOP * PANEL], pl.BF16]]):
    for rank in pl.range(2):
        vocab_gather_panels(logits[rank], panels[rank], active, selected[rank], device=rank)
