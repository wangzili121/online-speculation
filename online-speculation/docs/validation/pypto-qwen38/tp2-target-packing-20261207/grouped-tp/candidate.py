"""Existing four-row credit protocol with a configurable group count."""


def make_grouped_reduce(window_rows, groups):
    import pypto.language as pl
    import pypto.language.distributed as pld

    group_rows = window_rows // groups

    @pl.jit.inline(auto_scope=False)
    def reduce_groups(partial: pl.Tensor,
                      window: pld.DistributedTensor[[window_rows, 5120], pl.FP32],
                      signal: pld.DistributedTensor[[2, groups * 16], pl.INT32],
                      skip: pl.Tensor, out: pl.Tensor,
                      rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32]):
        # Group rows as the native Qwen verifier does, using the compact
        # draft window and the draft's existing residual rounding order.
        with pl.spmd(groups, name_hint="orthrus_tp_reduce_groups", allow_early_resolve=False):
            group = pl.tile.get_block_idx()
            first = group * group_rows
            credit = group * 16
            peer = 1 - rank
            local = pl.load(partial, [first, 0], [group_rows, 5120])
            pld.system.wait(signal, offsets=[peer, credit], expected=(epoch - 1) * 2, cmp=pld.WaitCmp.Ge)
            pld.tile.remote_store(local, window, peer=rank, offsets=[first, 0])
            pld.system.notify(signal, peer=peer, offsets=[rank, credit], value=1, op=pld.NotifyOp.AtomicAdd)
            pld.system.wait(signal, offsets=[peer, credit], expected=epoch * 2 - 1, cmp=pld.WaitCmp.Ge)
            if group_rows <= 2:
                remote = pld.tile.remote_load(window, peer=peer, offsets=[first, 0], shape=[group_rows, 5120])
                summed = pl.cast(pl.add(local, remote), pl.BF16, mode="rint")
                residual = pl.cast(pl.load(skip, [first, 0], [group_rows, 5120]), pl.FP32)
                result = pl.cast(pl.add(residual, pl.cast(summed, pl.FP32)), pl.BF16, mode="rint")
                pl.store(result, [first, 0], out)
            else:
                # Keep the four-row transfer but consume one row at a time in UB.
                for offset in pl.range(group_rows):
                    row = first + offset
                    own = pl.tile.slice(local, [1, 5120], [offset, 0])
                    remote_row = pld.tile.remote_load(window, peer=peer, offsets=[row, 0], shape=[1, 5120])
                    summed_row = pl.cast(pl.add(own, remote_row), pl.BF16, mode="rint")
                    residual_row = pl.cast(pl.load(skip, [row, 0], [1, 5120]), pl.FP32)
                    result_row = pl.cast(pl.add(residual_row, pl.cast(summed_row, pl.FP32)), pl.BF16, mode="rint")
                    pl.store(result_row, [row, 0], out)
            pld.system.notify(signal, peer=peer, offsets=[rank, credit], value=1, op=pld.NotifyOp.AtomicAdd)
            if epoch == 128:
                pld.system.wait(signal, offsets=[peer, credit], expected=epoch * 2, cmp=pld.WaitCmp.Ge)
                pld.system.notify(signal, peer=rank, offsets=[peer, credit], value=0 - epoch * 2,
                                  op=pld.NotifyOp.AtomicAdd)
        return out

    return reduce_groups
