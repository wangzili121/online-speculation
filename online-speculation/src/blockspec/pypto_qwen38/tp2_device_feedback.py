"""Copy TP2 verifier feedback into rank-zero learner buffers."""

import pypto.language as pl
import pypto.language.distributed as pld


TARGET_ROWS = 128
STEP_ROWS = 4
RANK_VOCAB = 124160
TILE = 256
TILES = RANK_VOCAB // TILE
WORKERS = 48


@pl.jit(auto_scope=False)
def stage_right(source: pl.Tensor[[TARGET_ROWS, RANK_VOCAB], pl.BF16],
                exchange: pld.DistributedTensor[[STEP_ROWS, RANK_VOCAB], pl.BF16],
                credit: pld.DistributedTensor[[2, 1], pl.INT32],
                first: pl.Scalar[pl.INT32], count: pl.Scalar[pl.INT32]):
    peer = pl.cast(0, pl.INT32)
    with pl.spmd(WORKERS, name_hint="orthrus_teacher_send") as ready:
        for task in pl.range(pl.tile.get_block_idx(), count * TILES, WORKERS):
            row, col = task // TILES, task % TILES * TILE
            logits = pl.load(source, [first + row, col], [1, TILE])
            pld.tile.remote_store(logits, exchange, peer=peer, offsets=[row, col])
    with pl.at(level=pl.Level.CORE_GROUP, deps=[ready], allow_early_resolve=False):
        pld.system.notify(credit, peer=peer, offsets=[1, 0], value=1, op=pld.NotifyOp.AtomicAdd)


@pl.jit(auto_scope=False)
def gather_teacher(source: pl.Tensor[[TARGET_ROWS, RANK_VOCAB], pl.BF16],
                   exchange: pld.DistributedTensor[[STEP_ROWS, RANK_VOCAB], pl.BF16],
                   credit: pld.DistributedTensor[[2, 1], pl.INT32],
                   target: pl.InOut[pl.Tensor], first: pl.Scalar[pl.INT32],
                   offset: pl.Scalar[pl.INT32], count: pl.Scalar[pl.INT32]):
    peer = pl.cast(0, pl.INT32)
    with pl.spmd(WORKERS, name_hint="orthrus_teacher_left") as local:
        for item in pl.range(pl.tile.get_block_idx(), count * TILES, WORKERS):
            row = item // TILES
            col = item % TILES * TILE
            logits = pl.tile.load(source, [first + row, col], [1, TILE],
                                  target_memory=pl.MemorySpace.Vec)
            pl.tile.store(logits, [offset + row, col], target)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="orthrus_teacher_wait",
               allow_early_resolve=False) as available:
        pld.system.wait(credit, offsets=[1, 0], expected=1, cmp=pld.WaitCmp.Ge)
    with pl.spmd(WORKERS, deps=[available, local], name_hint="orthrus_teacher_right") as written:
        for item in pl.range(pl.tile.get_block_idx(), count * TILES, WORKERS):
            row = item // TILES
            col = item % TILES * TILE
            logits = pld.tile.remote_load(exchange, peer=peer, offsets=[row, col], shape=[1, TILE])
            pl.store(logits, [offset + row, RANK_VOCAB + col], target)
    with pl.at(level=pl.Level.CORE_GROUP, deps=[written], allow_early_resolve=False):
        pld.system.notify(credit, peer=peer, offsets=[1, 0], value=-1, op=pld.NotifyOp.AtomicAdd)
    return target


@pl.jit.host
def transfer(left: pl.Tensor[[TARGET_ROWS, RANK_VOCAB], pl.BF16],
             right: pl.Tensor[[TARGET_ROWS, RANK_VOCAB], pl.BF16],
             destination: pl.InOut[pl.Tensor], first: pl.Scalar[pl.INT32],
             offset: pl.Scalar[pl.INT32], count: pl.Scalar[pl.INT32]):
    exchange = pld.alloc_window_buffer([STEP_ROWS, RANK_VOCAB], dtype=pl.BF16)
    credit = pld.alloc_window_buffer([2, 1], dtype=pl.INT32)
    peer = pld.window(exchange, [STEP_ROWS, RANK_VOCAB], dtype=pl.BF16)
    local = pld.window(exchange, [STEP_ROWS, RANK_VOCAB], dtype=pl.BF16)
    send_credit = pld.window(credit, [2, 1], dtype=pl.INT32)
    local_credit = pld.window(credit, [2, 1], dtype=pl.INT32)
    stage_right(right, peer, send_credit, first, count, device=1)
    gather_teacher(left, local, local_credit, destination, first, offset, count, device=0)


def make_peer_history(layers, pages, page_size, context):
    dim, tile_rows, workers = 256, 16, 32
    per_rank = 2 * context
    tiles = context // tile_rows
    pool_rows = layers * 2 * pages * page_size
    table_entries = context // page_size

    @pl.jit.inline
    def load_pair(key: pl.Tensor, value: pl.Tensor, table: pl.Tensor,
                  head: pl.Scalar[pl.INT32], pos: pl.Scalar[pl.INT32], past: pl.Scalar[pl.INT32]):
        n = pl.min(tile_rows, past - pos)
        block = pl.read(table, [pos // page_size])
        first = ((30 + head) * pages + block) * page_size + pos % page_size
        k = pl.tile.load(key, [first, 0], [tile_rows, dim], valid_shape=[n, dim])
        v = pl.tile.load(value, [first, 0], [tile_rows, dim], valid_shape=[n, dim])
        return pl.set_validshape(pl.fillpad(k, pad_value=pl.PadValue.zero), tile_rows, dim), \
               pl.set_validshape(pl.fillpad(v, pad_value=pl.PadValue.zero), tile_rows, dim)

    @pl.jit(auto_scope=False)
    def send(key: pl.Tensor, value: pl.Tensor, table: pl.Tensor[[table_entries], pl.INT32],
             exchange: pld.DistributedTensor[[2 * per_rank, dim], pl.BF16],
             credit: pld.DistributedTensor[[2, 1], pl.INT32], past: pl.Scalar[pl.INT32]):
        keys = pl.reshape(key, [pool_rows, dim])
        vals = pl.reshape(value, [pool_rows, dim])
        rank0 = pl.cast(0, pl.INT32)
        active = (past + tile_rows - 1) // tile_rows
        with pl.spmd(workers, name_hint="orthrus_history_peer_send") as ready:
            for task in pl.range(pl.tile.get_block_idx(), 2 * active, workers):
                head = task // active
                pos = task % active * tile_rows
                idx = head * context + pos
                k, v = load_pair(keys, vals, table, head, pos, past)
                pld.tile.remote_store(k, exchange, peer=rank0, offsets=[idx, 0])
                pld.tile.remote_store(v, exchange, peer=rank0, offsets=[per_rank + idx, 0])
        with pl.at(level=pl.Level.CORE_GROUP, deps=[ready], allow_early_resolve=False):
            pld.system.notify(credit, peer=rank0, offsets=[1, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.jit(auto_scope=False)
    def gather(key: pl.Tensor, value: pl.Tensor, table: pl.Tensor[[table_entries], pl.INT32],
               exchange: pld.DistributedTensor[[2 * per_rank, dim], pl.BF16],
               credit: pld.DistributedTensor[[2, 1], pl.INT32],
               key_out: pl.Out[pl.Tensor], value_out: pl.Out[pl.Tensor], past: pl.Scalar[pl.INT32]):
        keys = pl.reshape(key, [pool_rows, dim])
        vals = pl.reshape(value, [pool_rows, dim])
        out_k = pl.reshape(key_out, [2 * per_rank, dim])
        out_v = pl.reshape(value_out, [2 * per_rank, dim])
        rank0 = pl.cast(0, pl.INT32)
        with pl.spmd(workers, name_hint="orthrus_history_local") as local:
            for task in pl.range(pl.tile.get_block_idx(), 2 * tiles, workers):
                head = task // tiles
                pos = task % tiles * tile_rows
                row = task * tile_rows
                if pos < past:
                    k, v = load_pair(keys, vals, table, head, pos, past)
                    pl.tile.store(k, [row, 0], out_k)
                    pl.tile.store(v, [row, 0], out_v)
                else:
                    zero = pl.tile.full([tile_rows, dim], dtype=pl.BF16, value=0.)
                    pl.tile.store(zero, [row, 0], out_k)
                    pl.tile.store(zero, [row, 0], out_v)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="orthrus_history_wait",
                   allow_early_resolve=False) as available:
            pld.system.wait(credit, offsets=[1, 0], expected=1, cmp=pld.WaitCmp.Ge)
        with pl.spmd(workers, deps=[local, available], name_hint="orthrus_history_peer_receive") as done:
            for task in pl.range(pl.tile.get_block_idx(), 2 * tiles, workers):
                pos = task % tiles * tile_rows
                row = task * tile_rows
                if pos < past:
                    k_remote = pld.tile.remote_load(exchange, peer=rank0, offsets=[row, 0], shape=[tile_rows, dim])
                    v_remote = pld.tile.remote_load(exchange, peer=rank0, offsets=[per_rank + row, 0], shape=[tile_rows, dim])
                    pl.tile.store(k_remote, [per_rank + row, 0], out_k)
                    pl.tile.store(v_remote, [per_rank + row, 0], out_v)
                else:
                    zero_peer = pl.tile.full([tile_rows, dim], dtype=pl.BF16, value=0.)
                    pl.tile.store(zero_peer, [per_rank + row, 0], out_k)
                    pl.tile.store(zero_peer, [per_rank + row, 0], out_v)
        with pl.at(level=pl.Level.CORE_GROUP, deps=[done], allow_early_resolve=False):
            pld.system.notify(credit, peer=rank0, offsets=[1, 0], value=-1, op=pld.NotifyOp.AtomicAdd)
        return key_out, value_out

    @pl.jit.host
    def entry(key: pl.Tensor, value: pl.Tensor, table: pl.Tensor,
              out_key: pl.Out[pl.Tensor], out_value: pl.Out[pl.Tensor], past: pl.Scalar[pl.INT32]):
        exchange = pld.alloc_window_buffer([2 * per_rank, dim], dtype=pl.BF16)
        credit = pld.alloc_window_buffer([2, 1], dtype=pl.INT32)
        sender = pld.window(exchange, [2 * per_rank, dim], dtype=pl.BF16)
        receiver = pld.window(exchange, [2 * per_rank, dim], dtype=pl.BF16)
        signal = pld.window(credit, [2, 1], dtype=pl.INT32)
        ready = pld.window(credit, [2, 1], dtype=pl.INT32)
        send(key[1], value[1], table[1], sender, signal, past, device=1)
        gather(key[0], value[0], table[0], receiver, ready, out_key, out_value, past, device=0)

    return entry
