"""Publish paired FFN down projection directly into the FP32 TP window."""

import pypto.language as pl
import pypto.language.distributed as pld

H = 5120


@pl.jit.inline(auto_scope=False)
def down_direct(x: pl.Tensor, w: pl.Tensor, window: pld.DistributedTensor[[16384,H],pl.FP32],
                signal: pld.DistributedTensor[[2,1],pl.INT32], out: pl.Tensor,
                residual: pl.Tensor, rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32]):
    rows = pl.tensor.dim(x, 0)
    blocks = pl.system.available_cluster_count()
    panels = H // 128
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="orthrus_down_direct_reuse",
               allow_early_resolve=False) as reuse:
        for peer in pl.range(2):
            pld.system.wait(signal, offsets=[peer, 0], expected=(epoch - 1) * 2, cmp=pld.WaitCmp.Ge)
    with pl.spmd(blocks, name_hint="orthrus_down_direct_publish", deps=[reuse]) as publish:
        for tile in pl.range(pl.tile.get_block_idx(), rows // 256 * panels, blocks):
            row = tile // panels * 256
            col = tile % panels * 128
            acc0 = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            acc1 = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for k in pl.pipeline(0, 34, stage=2):
                weights = pl.tile.load(w, [col, k * 256], [128, 256], target_memory=pl.Mem.Mat)
                transposed = pl.tile.transpose_view(weights)
                lhs0 = pl.tile.load(x, [row, k * 256], [128, 256], target_memory=pl.Mem.Mat)
                acc0 = pl.tile.matmul_acc(acc0, lhs0, transposed, init_cond=k == 0)
                lhs1 = pl.tile.load(x, [row + 128, k * 256], [128, 256], target_memory=pl.Mem.Mat)
                acc1 = pl.tile.matmul_acc(acc1, lhs1, transposed, init_cond=k == 0)
            pl.store(acc1, [row + 128, col], window)
            pl.store(acc0, [row, col], window)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="orthrus_down_direct_ready", deps=[publish]) as ready:
        for peer in pl.range(2):
            pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="orthrus_down_direct_wait",
               deps=[ready], allow_early_resolve=False) as wait:
        pld.system.wait(signal, offsets=[1 - rank, 0], expected=epoch * 2 - 1, cmp=pld.WaitCmp.Ge)
    with pl.spmd(32, name_hint="orthrus_down_direct_reduce", deps=[wait]) as reduce:
        for pair in pl.pipeline(pl.tile.get_block_idx(), rows // 2, 32, stage=2):
            own = pl.load(window, [pair * 2, 0], [2, H])
            remote = pld.tile.remote_load(window, peer=1 - rank, offsets=[pair * 2, 0], shape=[2, H])
            # The standard verifier reduces both FP32 partials before rounding.
            value = pl.cast(pl.add(own, remote), pl.BF16, mode="rint")
            skip = pl.cast(pl.load(residual, [pair * 2, 0], [2, H]), pl.FP32)
            result = pl.cast(pl.add(pl.cast(value, pl.FP32), skip), pl.BF16, mode="rint")
            pl.store(result, [pair * 2, 0], out)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="orthrus_down_direct_release", deps=[reduce]):
        for peer in pl.range(2):
            pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    return out
