"""Current M256 whole-window draft reduction."""

import pypto.language as pl
import pypto.language.distributed as pld

ROWS = 256


@pl.jit.inline(auto_scope=False)
def reduce_draft(partial: pl.Tensor,
                 window: pld.DistributedTensor[[ROWS, 5120], pl.FP32],
                 signal: pld.DistributedTensor[[2, 1], pl.INT32], out: pl.Tensor,
                 residual_input: pl.Tensor,
                 rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32]):
    # Both ranks must retire the preceding read before either overwrites its window.
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="orthrus_tp_reuse",
               allow_early_resolve=False) as reuse:
        for peer in pl.range(2):
            pld.system.wait(signal, offsets=[peer, 0], expected=(epoch - 1) * 2, cmp=pld.WaitCmp.Ge)
    with pl.spmd(32, name_hint="orthrus_tp_publish", deps=[reuse]) as publish:
        for tile in pl.range(pl.tile.get_block_idx(), ROWS // 4 * 10, 32):
            row = tile // 10 * 4
            col = tile % 10 * 512
            value = pl.load(partial, [row, col], [4, 512])
            pld.tile.remote_store(value, window, peer=rank, offsets=[row, col])
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="orthrus_tp_ready", deps=[publish]) as ready:
        for peer in pl.range(2):
            pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="orthrus_tp_wait",
               deps=[ready], allow_early_resolve=False) as wait:
        pld.system.wait(signal, offsets=[1 - rank, 0], expected=epoch * 2 - 1, cmp=pld.WaitCmp.Ge)
    with pl.spmd(32, name_hint="orthrus_tp_reduce", deps=[wait]) as reduced:
        for tile in pl.range(pl.tile.get_block_idx(), ROWS // 4 * 10, 32):
            row = tile // 10 * 4
            col = tile % 10 * 512
            own = pl.load(partial, [row, col], [4, 512])
            other = pld.tile.remote_load(window, peer=1 - rank, offsets=[row, col], shape=[4, 512])
            rounded_sum = pl.cast(pl.add(own, other), pl.BF16, mode="rint")
            skip = pl.cast(pl.load(residual_input, [row, col], [4, 512]), pl.FP32)
            with_skip = pl.cast(pl.add(skip, pl.cast(rounded_sum, pl.FP32)), pl.BF16, mode="rint")
            out = pl.store(with_skip, [row, col], out)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="orthrus_tp_release", deps=[reduced]):
        for peer in pl.range(2):
            pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    return out
