"""Group two adjacent draft rows under one TP2 ready and retirement credit."""


def make_paired_reduce(window_rows, physical_rows):
    import pypto.language as pl
    import pypto.language.distributed as pld

    signal_columns = 16 * window_rows

    @pl.jit.inline(auto_scope=False)
    def reduce(partial: pl.Tensor,
               window: pld.DistributedTensor[[window_rows, 5120], pl.FP32],
               signal: pld.DistributedTensor[[2, signal_columns], pl.INT32],
               skip: pl.Tensor, out: pl.Tensor, rank: pl.Scalar[pl.INT32],
               epoch: pl.Scalar[pl.INT32], width: pl.Scalar[pl.INT32], second: pl.Scalar[pl.INT32]):
        with pl.spmd(window_rows // 2, name_hint="orthrus_tp_reduce_row_pairs", allow_early_resolve=False):
            first = pl.tile.get_block_idx() * 2
            column = first * 16
            active = pl.max(0, pl.min(2, width - first))
            if first >= physical_rows:
                active = pl.max(0, pl.min(2, second - (first - physical_rows)))
            other = 1 - rank
            if active > 0:
                pld.system.wait(signal, offsets=[other, column], expected=(epoch - 1) * 2, cmp=pld.WaitCmp.Ge)
                for offset in pl.range(active):
                    row = first + offset
                    payload = pl.load(partial, [row, 0], [1, 5120])
                    pld.tile.remote_store(payload, window, peer=rank, offsets=[row, 0])
                pld.system.notify(signal, peer=other, offsets=[rank, column], value=1, op=pld.NotifyOp.AtomicAdd)
                pld.system.wait(signal, offsets=[other, column], expected=epoch * 2 - 1, cmp=pld.WaitCmp.Ge)
                for offset in pl.range(active):
                    row = first + offset
                    total = pl.tile.full([1, 5120], dtype=pl.FP32, value=0.)
                    for peer in pl.range(2):
                        value = pld.tile.remote_load(window, peer=peer, offsets=[row, 0], shape=[1, 5120])
                        total = pl.add(total, value)
                    reduced = pl.cast(total, pl.BF16, mode="rint")
                    residual = pl.cast(pl.load(skip, [row, 0], [1, 5120]), pl.FP32)
                    result = pl.cast(pl.add(residual, pl.cast(reduced, pl.FP32)), pl.BF16, mode="rint")
                    pl.store(result, [row, 0], out)
                pld.system.notify(signal, peer=other, offsets=[rank, column], value=1, op=pld.NotifyOp.AtomicAdd)
                if epoch == 128:
                    pld.system.wait(signal, offsets=[other, column], expected=epoch * 2, cmp=pld.WaitCmp.Ge)
                    pld.system.notify(signal, peer=rank, offsets=[other, column], value=0 - epoch * 2,
                                      op=pld.NotifyOp.AtomicAdd)
            for offset in pl.range(active, 2):
                pl.store(pl.tile.full([1, 5120], dtype=pl.BF16, value=0.), [first + offset, 0], out)
        return out
    return reduce
