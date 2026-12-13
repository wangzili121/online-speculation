"""TP4 residual reduction for dense four-lane and width-masked eight-lane graphs."""

from __future__ import annotations

import pypto.language as pl
import pypto.language.distributed as pld

from ..tp4_attention import CONTEXT
from ..tp4_mesh import HIDDEN, RANKS, REDUCE_TILE, REDUCE_WORKERS
from .narrow8_abi import CHUNK, LANES


EARLY_M128 = CONTEXT == 4096


@pl.jit.inline
def reduce_target_residual(
    partial: pl.InOut[pld.DistributedTensor[[WINDOW_ROWS, WINDOW_COLS], pl.FP32]],
    signal: pl.InOut[pld.DistributedTensor[[RANKS * REDUCE_WORKERS, 1], pl.INT32]],
    residual: pl.Tensor[[ROWS, HIDDEN], pl.BF16],
    restored: pl.Out[pl.Tensor[[ROWS, HIDDEN], pl.BF16]],
    width_0: pl.Scalar[pl.INDEX], width_1: pl.Scalar[pl.INDEX],
    width_2: pl.Scalar[pl.INDEX], width_3: pl.Scalar[pl.INDEX],
    width_4: pl.Scalar[pl.INDEX], width_5: pl.Scalar[pl.INDEX],
    width_6: pl.Scalar[pl.INDEX], width_7: pl.Scalar[pl.INDEX],
    WINDOW_ROWS: pl.constexpr, WINDOW_COLS: pl.constexpr, DIRECT: pl.constexpr,
    ROWS: pl.constexpr, WORKERS: pl.constexpr,
):
    pl.static_assert(REDUCE_WORKERS == 2 * LANES, "Each verifier lane owns two reducers")
    with pl.spmd(WORKERS, allow_early_resolve=EARLY_M128, name_hint="tp4_target_active_reduce"):
        worker = pl.tile.get_block_idx()
        rank = pld.system.rank(pld.system.get_comm_ctx(partial))
        cell = worker * RANKS + rank
        for peer in pl.range(RANKS):
            if peer != rank:
                pld.system.notify(signal, peer, [cell, 0], 1, op=pld.NotifyOp.AtomicAdd)
        for peer in pl.range(RANKS):
            if peer != rank:
                pld.system.wait(signal, [worker * RANKS + peer, 0], 1, cmp=pld.WaitCmp.Ge)

        # M64 always transfers four complete lanes. M128 can mask each tail.
        rows = ROWS // WORKERS
        if ROWS == 64:
            lane = worker // 2
            width = width_0
            if lane == 1:
                width = width_1
            elif lane == 2:
                width = width_2
            elif lane == 3:
                width = width_3
            elif lane == 4:
                width = width_4
            elif lane == 5:
                width = width_5
            elif lane == 6:
                width = width_6
            elif lane == 7:
                width = width_7
            first = worker % 2 * (CHUNK // 2)
            if width <= first:
                rows = 0
            elif width < first + CHUNK // 2:
                rows = width - first
        tiles_per_row = HIDDEN // REDUCE_TILE
        if DIRECT and CONTEXT == 4096:
            # Each tile has one owner across TP4. Read all originals before
            # replacing any copy. Return a distinct local-first sum to each rank.
            pl.static_assert(RANKS == 4, "The four output orders are TP4-specific")
            if ROWS == 32 and WORKERS == 16:
                # Ten tiles per worker. Spread the two extra tiles across TP4.
                first_tile = pl.cast((rank + worker * 2) % RANKS, pl.INT32)
            else:
                first_tile = rank
            for tile in pl.range(first_tile, rows * tiles_per_row, RANKS):
                row = worker * (ROWS // WORKERS) + tile // tiles_per_row
                col = tile % tiles_per_row * REDUCE_TILE
                local = pl.load(partial, [row, col], [1, REDUCE_TILE])
                zero_rank = rank - rank
                x0 = local
                if rank != 0:
                    x0 = pld.tile.remote_load(partial, peer=zero_rank + 0, offsets=[row, col],
                                              shape=[1, REDUCE_TILE])
                x1 = local
                if rank != 1:
                    x1 = pld.tile.remote_load(partial, peer=zero_rank + 1, offsets=[row, col],
                                              shape=[1, REDUCE_TILE])
                x2 = local
                if rank != 2:
                    x2 = pld.tile.remote_load(partial, peer=zero_rank + 2, offsets=[row, col],
                                              shape=[1, REDUCE_TILE])
                x3 = local
                if rank != 3:
                    x3 = pld.tile.remote_load(partial, peer=zero_rank + 3, offsets=[row, col],
                                              shape=[1, REDUCE_TILE])
                y0 = pl.add(pl.add(pl.add(x0, x1), x2), x3)
                y1 = pl.add(pl.add(pl.add(x1, x0), x2), x3)
                y2 = pl.add(pl.add(pl.add(x2, x0), x1), x3)
                y3 = pl.add(pl.add(pl.add(x3, x0), x1), x2)
                if rank == 0:
                    partial = pl.store(y0, [row, col], partial)
                else:
                    pld.remote_store(y0, partial, zero_rank + 0, [row, col])
                if rank == 1:
                    partial = pl.store(y1, [row, col], partial)
                else:
                    pld.remote_store(y1, partial, zero_rank + 1, [row, col])
                if rank == 2:
                    partial = pl.store(y2, [row, col], partial)
                else:
                    pld.remote_store(y2, partial, zero_rank + 2, [row, col])
                if rank == 3:
                    partial = pl.store(y3, [row, col], partial)
                else:
                    pld.remote_store(y3, partial, zero_rank + 3, [row, col])

            # Wait for all owners before consuming the local FP32 results.
            for peer in pl.range(RANKS):
                if peer != rank:
                    pld.system.notify(signal, peer, [cell, 0], 1, op=pld.NotifyOp.AtomicAdd)
            for peer in pl.range(RANKS):
                if peer != rank:
                    pld.system.wait(signal, [worker * RANKS + peer, 0], 2, cmp=pld.WaitCmp.Ge)

            # Only the local epilogue uses full rows. Keep the 4 KiB peer transfers.
            for offset in pl.pipeline(rows, stage=2):
                row = worker * (ROWS // WORKERS) + offset
                sum_row = pl.load(partial, [row, 0], [1, HIDDEN])
                skip_row = pl.tile.cast(pl.tile.load(residual, [row, 0], [1, HIDDEN]), pl.FP32)
                restored = pl.store(pl.tile.cast(pl.tile.add(skip_row, sum_row), pl.BF16, mode="rint"),
                                    [row, 0], restored)
            if ROWS == 64:
                pad_row = pl.tile.full([1, HIDDEN], dtype=pl.BF16, value=0.0)
                for offset in pl.range(rows, ROWS // WORKERS):
                    row = worker * (ROWS // WORKERS) + offset
                    restored = pl.store(pad_row, [row, 0], restored)
        else:
            for tile in pl.range(rows * tiles_per_row):
                row = worker * (ROWS // WORKERS) + tile // tiles_per_row
                col = tile % tiles_per_row * REDUCE_TILE
                source_row = row
                source_col = col
                if not DIRECT:
                    source_row = 0
                    source_col = row * HIDDEN + col
                acc = pl.load(partial, [source_row, source_col], [1, REDUCE_TILE])
                for peer in pl.range(RANKS):
                    if peer != rank:
                        remote = pld.tile.remote_load(partial, peer=peer, offsets=[source_row, source_col],
                                                      shape=[1, REDUCE_TILE])
                        acc = pl.add(acc, remote)
                base = pl.tile.cast(pl.tile.load(residual, [row, col], [1, REDUCE_TILE]), pl.FP32)
                restored = pl.store(pl.tile.cast(pl.tile.add(base, acc), pl.BF16, mode="rint"), [row, col], restored)
            zero = pl.tile.full([1, REDUCE_TILE], dtype=pl.BF16, value=0.0)
            for tile in pl.range(rows * tiles_per_row, (CHUNK // 2) * tiles_per_row):
                row = worker * (ROWS // WORKERS) + tile // tiles_per_row
                col = tile % tiles_per_row * REDUCE_TILE
                restored = pl.store(zero, [row, col], restored)

            # Keep the original two-phase window reuse protocol for empty workers too.
            for peer in pl.range(RANKS):
                if peer != rank:
                    pld.system.notify(signal, peer, [cell, 0], 1, op=pld.NotifyOp.AtomicAdd)
            for peer in pl.range(RANKS):
                if peer != rank:
                    pld.system.wait(signal, [worker * RANKS + peer, 0], 2, cmp=pld.WaitCmp.Ge)
        for peer in pl.range(RANKS):
            if peer != rank:
                pld.system.notify(signal, rank, [worker * RANKS + peer, 0], -2, op=pld.NotifyOp.AtomicAdd)
    return partial, signal, restored
