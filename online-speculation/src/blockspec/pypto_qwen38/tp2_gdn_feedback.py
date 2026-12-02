"""Snapshot the last three GDN layers for the colocated TP2 learner."""

HISTORY_LAYERS = (45, 46, 47)
STATE_ROWS = 3072
STATE_WIDTH = 128


def make_gdn_history():
    import pypto.language as pl
    import pypto.language.distributed as pld

    tile_rows = 32
    tiles_per_layer = STATE_ROWS // tile_rows
    transfer_rows = len(HISTORY_LAYERS) * STATE_ROWS
    tasks = transfer_rows // tile_rows
    first_layer = HISTORY_LAYERS[0]

    @pl.jit
    def publish(source: pl.Tensor[[32, 48, 24, 128, 128], pl.FP32],
                data: pld.DistributedTensor[[transfer_rows, STATE_WIDTH], pl.FP32],
                signal: pld.DistributedTensor[[2, 1], pl.INT32],
                slot: pl.Scalar[pl.INT32]):
        peer = pl.cast(1, pl.INT32)
        rank_zero = pl.cast(0, pl.INT32)
        flat = pl.reshape(source, [32 * 48 * STATE_ROWS, STATE_WIDTH])
        with pl.spmd(tasks, name_hint="orthrus_feedback_publish") as ready:
            task = pl.tile.get_block_idx()
            row = (slot * 48 + first_layer) * STATE_ROWS + task * tile_rows
            state = pl.load(flat, [row, 0], [tile_rows, STATE_WIDTH], target_memory=pl.MemorySpace.Vec)
            pld.tile.remote_store(state, data, peer=peer, offsets=[task * tile_rows, 0])
        with pl.at(level=pl.Level.CORE_GROUP, deps=[ready], name_hint="orthrus_feedback_ready"):
            pld.system.notify(signal, peer=rank_zero, offsets=[1, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.jit
    def snapshot(source: pl.Tensor[[32, 48, 24, 128, 128], pl.FP32],
                 data: pld.DistributedTensor[[transfer_rows, STATE_WIDTH], pl.FP32],
                 signal: pld.DistributedTensor[[2, 1], pl.INT32],
                 first: pl.InOut[pl.Tensor[[2 * STATE_ROWS, STATE_WIDTH], pl.FP32]],
                 second: pl.InOut[pl.Tensor[[2 * STATE_ROWS, STATE_WIDTH], pl.FP32]],
                 third: pl.InOut[pl.Tensor[[2 * STATE_ROWS, STATE_WIDTH], pl.FP32]],
                 slot: pl.Scalar[pl.INT32]):
        peer = pl.cast(1, pl.INT32)
        rank_zero = pl.cast(0, pl.INT32)
        flat = pl.reshape(source, [32 * 48 * STATE_ROWS, STATE_WIDTH])
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="orthrus_feedback_wait", allow_early_resolve=False) as ready:
            pld.system.wait(signal, offsets=[1, 0], expected=1, cmp=pld.WaitCmp.Ge)
        with pl.spmd(tasks, deps=[ready],
                     name_hint="orthrus_feedback_state") as stored:
            task = pl.tile.get_block_idx()
            src_row = (slot * 48 + first_layer) * STATE_ROWS + task * tile_rows
            dst_row = (task % tiles_per_layer) * tile_rows
            local = pl.load(flat, [src_row, 0], [tile_rows, STATE_WIDTH], target_memory=pl.MemorySpace.Vec)
            remote = pld.tile.remote_load(data, peer=peer, offsets=[task * tile_rows, 0],
                                          shape=[tile_rows, STATE_WIDTH])
            if task < tiles_per_layer:
                pl.store(local, [dst_row, 0], first)
                pl.store(remote, [STATE_ROWS + dst_row, 0], first)
            elif task < 2 * tiles_per_layer:
                pl.store(local, [dst_row, 0], second)
                pl.store(remote, [STATE_ROWS + dst_row, 0], second)
            else:
                pl.store(local, [dst_row, 0], third)
                pl.store(remote, [STATE_ROWS + dst_row, 0], third)
        with pl.at(level=pl.Level.CORE_GROUP, deps=[stored],
                   name_hint="orthrus_feedback_reset", allow_early_resolve=False):
            pld.system.notify(signal, peer=rank_zero, offsets=[1, 0], value=-1, op=pld.NotifyOp.AtomicAdd)
        return first, second, third

    @pl.jit.host
    def entry(source: pl.Tensor[[2, 32, 48, 24, 128, 128], pl.FP32],
              first: pl.InOut[pl.Tensor[[2 * STATE_ROWS, STATE_WIDTH], pl.FP32]],
              second: pl.InOut[pl.Tensor[[2 * STATE_ROWS, STATE_WIDTH], pl.FP32]],
              third: pl.InOut[pl.Tensor[[2 * STATE_ROWS, STATE_WIDTH], pl.FP32]],
              slot: pl.Scalar[pl.INT32]):
        data_buffer = pld.alloc_window_buffer([transfer_rows, STATE_WIDTH], dtype=pl.FP32)
        signal_buffer = pld.alloc_window_buffer([2, 1], dtype=pl.INT32)
        sender_data = pld.window(data_buffer, [transfer_rows, STATE_WIDTH], dtype=pl.FP32)
        sender_signal = pld.window(signal_buffer, [2, 1], dtype=pl.INT32)
        publish(source[1], sender_data, sender_signal, slot, device=1)
        receiver_data = pld.window(data_buffer, [transfer_rows, STATE_WIDTH], dtype=pl.FP32)
        receiver_signal = pld.window(signal_buffer, [2, 1], dtype=pl.INT32)
        snapshot(source[0], receiver_data, receiver_signal, first, second, third, slot, device=0)

    return entry
