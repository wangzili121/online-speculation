"""Transfer large Orthrus learner shards and recurrent history through a TP2 window."""

import pypto.language as pl
import pypto.language.distributed as pld

from .tp2_gdn_feedback import HISTORY_LAYERS, STATE_ROWS, STATE_WIDTH, make_history_kernels


COLUMNS = 1024
MAX_ROWS = 25600
NARROW_ROWS = 15360
GROUP_ROWS = 3 * NARROW_ROWS
WINDOW_ROWS = GROUP_ROWS
TILE = 32
WORKERS = 48
ATTENTION_BANKS = (9, 14)
BANKS = (0, 1, 2, *ATTENTION_BANKS)
QUERY_ROWS = 2 * NARROW_ROWS
WINDOW_BYTES = WINDOW_ROWS * COLUMNS * 2
HISTORY_ROWS = len(HISTORY_LAYERS) * STATE_ROWS
RECORD_SHAPE = (2, 32, 48, 24, STATE_WIDTH, STATE_WIDTH)
HISTORY_SHAPE = (2 * STATE_ROWS, STATE_WIDTH)
send_history, gather_history = make_history_kernels()


@pl.jit.inline(auto_scope=False)
def stage(source: pl.Tensor,
          payload: pld.DistributedTensor[[WINDOW_ROWS, COLUMNS], pl.BF16],
          credit: pld.DistributedTensor[[2, 1], pl.INT32]):
    receiver = pl.cast(1, pl.INT32)
    tiles = pl.tensor.dim(source, 0) // TILE
    with pl.spmd(WORKERS, name_hint="orthrus_share_publish") as written:
        for tile in pl.range(pl.tile.get_block_idx(), tiles, WORKERS):
            row = tile * TILE
            values = pl.load(source, [row, 0], [TILE, COLUMNS], target_memory=pl.MemorySpace.Vec)
            pld.tile.remote_store(values, payload, peer=receiver, offsets=[row, 0])
    with pl.at(level=pl.Level.CORE_GROUP, deps=[written], name_hint="orthrus_share_ready"):
        pld.system.notify(credit, peer=receiver, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)


@pl.jit.inline(auto_scope=False)
def install(payload: pld.DistributedTensor[[WINDOW_ROWS, COLUMNS], pl.BF16],
            credit: pld.DistributedTensor[[2, 1], pl.INT32],
            target: pl.InOut[pl.Tensor]):
    receiver = pl.cast(1, pl.INT32)
    tiles = pl.tensor.dim(target, 0) // TILE
    with pl.at(level=pl.Level.CORE_GROUP, allow_early_resolve=False,
               name_hint="orthrus_share_wait") as ready:
        pld.system.wait(credit, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)
    with pl.spmd(WORKERS, deps=[ready], name_hint="orthrus_share_install") as written:
        for tile in pl.range(pl.tile.get_block_idx(), tiles, WORKERS):
            row = tile * TILE
            values = pld.tile.remote_load(payload, peer=receiver, offsets=[row, 0], shape=[TILE, COLUMNS])
            pl.store(values, [row, 0], target)
    with pl.at(level=pl.Level.CORE_GROUP, deps=[written], allow_early_resolve=False,
               name_hint="orthrus_share_release"):
        pld.system.notify(credit, peer=receiver, offsets=[0, 0], value=-1, op=pld.NotifyOp.AtomicAdd)
    return target


@pl.jit(auto_scope=False)
def stage_wide(source: pl.Tensor[[MAX_ROWS, COLUMNS], pl.BF16],
               data: pld.DistributedTensor[[WINDOW_ROWS, COLUMNS], pl.BF16],
               signal: pld.DistributedTensor[[2, 1], pl.INT32]):
    stage(source, data, signal)


@pl.jit(auto_scope=False)
def stage_narrow(first: pl.Tensor[[NARROW_ROWS, COLUMNS], pl.BF16],
                 second: pl.Tensor[[NARROW_ROWS, COLUMNS], pl.BF16],
                 third: pl.Tensor[[NARROW_ROWS, COLUMNS], pl.BF16],
                 data: pld.DistributedTensor[[WINDOW_ROWS, COLUMNS], pl.BF16],
                 signal: pld.DistributedTensor[[2, 1], pl.INT32]):
    receiver = pl.cast(1, pl.INT32)
    with pl.spmd(WORKERS, name_hint="orthrus_share_narrow_group") as written:
        for tile in pl.range(pl.tile.get_block_idx(), GROUP_ROWS // TILE, WORKERS):
            row = tile * TILE
            source_row = row % NARROW_ROWS
            if row < NARROW_ROWS:
                block = pl.load(first, [source_row, 0], [TILE, COLUMNS], target_memory=pl.MemorySpace.Vec)
                pld.tile.remote_store(block, data, peer=receiver, offsets=[row, 0])
            elif row < 2 * NARROW_ROWS:
                block = pl.load(second, [source_row, 0], [TILE, COLUMNS], target_memory=pl.MemorySpace.Vec)
                pld.tile.remote_store(block, data, peer=receiver, offsets=[row, 0])
            else:
                block = pl.load(third, [source_row, 0], [TILE, COLUMNS], target_memory=pl.MemorySpace.Vec)
                pld.tile.remote_store(block, data, peer=receiver, offsets=[row, 0])
    with pl.at(level=pl.Level.CORE_GROUP, deps=[written], name_hint="orthrus_share_group_ready"):
        pld.system.notify(signal, peer=receiver, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)


@pl.jit(auto_scope=False)
def install_wide(data: pld.DistributedTensor[[WINDOW_ROWS, COLUMNS], pl.BF16],
                 signal: pld.DistributedTensor[[2, 1], pl.INT32],
                 target: pl.InOut[pl.Tensor[[MAX_ROWS, COLUMNS], pl.BF16]]):
    return install(data, signal, target)


@pl.jit(auto_scope=False)
def install_narrow(data: pld.DistributedTensor[[WINDOW_ROWS, COLUMNS], pl.BF16],
                   signal: pld.DistributedTensor[[2, 1], pl.INT32],
                   target: pl.InOut[pl.Tensor[[GROUP_ROWS, COLUMNS], pl.BF16]]):
    return install(data, signal, target)


@pl.jit(auto_scope=False)
def stage_attention(
    q: pl.Tensor[[QUERY_ROWS, COLUMNS], pl.BF16], o: pl.Tensor[[NARROW_ROWS, COLUMNS], pl.BF16],
    data: pld.DistributedTensor[[WINDOW_ROWS, COLUMNS], pl.BF16],
    credit: pld.DistributedTensor[[2, 1], pl.INT32],
):
    peer_rank = pl.cast(1, pl.INT32)
    with pl.spmd(WORKERS, name_hint="orthrus_full_weight_send") as staged:
        for tile in pl.range(pl.tile.get_block_idx(), WINDOW_ROWS // TILE, WORKERS):
            row = tile * TILE
            if row < QUERY_ROWS:
                q_tile = pl.load(q, [row, 0], [TILE, COLUMNS])
                pld.tile.remote_store(q_tile, data, peer=peer_rank, offsets=[row, 0])
            else:
                o_tile = pl.load(o, [row - QUERY_ROWS, 0], [TILE, COLUMNS])
                pld.tile.remote_store(o_tile, data, peer=peer_rank, offsets=[row, 0])
    with pl.at(level=pl.Level.CORE_GROUP, deps=[staged], name_hint="orthrus_full_weight_ready"):
        pld.system.notify(credit, peer=peer_rank, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)


@pl.jit(auto_scope=False)
def install_attention(
    data: pld.DistributedTensor[[WINDOW_ROWS, COLUMNS], pl.BF16], credit: pld.DistributedTensor[[2, 1], pl.INT32],
    q: pl.InOut[pl.Tensor[[QUERY_ROWS, COLUMNS], pl.BF16]], o: pl.InOut[pl.Tensor[[NARROW_ROWS, COLUMNS], pl.BF16]],
):
    peer_rank = pl.cast(1, pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="orthrus_full_weight_wait",
               allow_early_resolve=False) as ready:
        pld.system.wait(credit, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)
    with pl.spmd(WORKERS, deps=[ready], name_hint="orthrus_full_weight_install") as stored:
        for tile in pl.range(pl.tile.get_block_idx(), WINDOW_ROWS // TILE, WORKERS):
            row = tile * TILE
            value = pld.tile.remote_load(data, peer=peer_rank, offsets=[row, 0], shape=[TILE, COLUMNS])
            if row < QUERY_ROWS:
                pl.store(value, [row, 0], q)
            else:
                pl.store(value, [row - QUERY_ROWS, 0], o)
    with pl.at(level=pl.Level.CORE_GROUP, deps=[stored], name_hint="orthrus_full_weight_release",
               allow_early_resolve=False):
        pld.system.notify(credit, peer=peer_rank, offsets=[0, 0], value=-1, op=pld.NotifyOp.AtomicAdd)
    return q, o


@pl.jit.host
def publish_shared(source_wide: pl.Tensor[[MAX_ROWS, COLUMNS], pl.BF16],
                   target_wide: pl.InOut[pl.Tensor[[MAX_ROWS, COLUMNS], pl.BF16]],
                   first_narrow: pl.Tensor[[NARROW_ROWS, COLUMNS], pl.BF16],
                   second_narrow: pl.Tensor[[NARROW_ROWS, COLUMNS], pl.BF16],
                   third_narrow: pl.Tensor[[NARROW_ROWS, COLUMNS], pl.BF16],
                   target_narrow: pl.InOut[pl.Tensor[[GROUP_ROWS, COLUMNS], pl.BF16]],
                   query: pl.Tensor[[QUERY_ROWS, COLUMNS], pl.BF16],
                   output: pl.Tensor[[NARROW_ROWS, COLUMNS], pl.BF16],
                   target_query: pl.InOut[pl.Tensor[[QUERY_ROWS, COLUMNS], pl.BF16]],
                   target_output: pl.InOut[pl.Tensor[[NARROW_ROWS, COLUMNS], pl.BF16]],
                   state: pl.Tensor[[2, 32, 48, 24, STATE_WIDTH, STATE_WIDTH], pl.FP32],
                   first: pl.InOut[pl.Tensor[[2 * STATE_ROWS, STATE_WIDTH], pl.FP32]],
                   second: pl.InOut[pl.Tensor[[2 * STATE_ROWS, STATE_WIDTH], pl.FP32]],
                   third: pl.InOut[pl.Tensor[[2 * STATE_ROWS, STATE_WIDTH], pl.FP32]],
                   mode: pl.Scalar[pl.INT32], slot: pl.Scalar[pl.INT32]):
    # The learner uses these directions sequentially. Each branch resets its credit before the next call.
    data = pld.alloc_window_buffer(WINDOW_BYTES)
    signal = pld.alloc_window_buffer([2, 1], dtype=pl.INT32)
    sender_signal = pld.window(signal, [2, 1], dtype=pl.INT32)
    receiver_signal = pld.window(signal, [2, 1], dtype=pl.INT32)
    if mode == 3:
        remote_state = pld.window(data, [HISTORY_ROWS, STATE_WIDTH], dtype=pl.FP32)
        local_state = pld.window(data, [HISTORY_ROWS, STATE_WIDTH], dtype=pl.FP32)
        send_history(state[1], remote_state, sender_signal, slot, device=1)
        gather_history(state[0], local_state, receiver_signal, first, second, third, slot, device=0)
    else:
        sender = pld.window(data, [WINDOW_ROWS, COLUMNS], dtype=pl.BF16)
        receiver = pld.window(data, [WINDOW_ROWS, COLUMNS], dtype=pl.BF16)
        if mode == 2:
            stage_attention(query, output, sender, sender_signal, device=0)
            install_attention(receiver, receiver_signal, target_query, target_output, device=1)
        elif mode == 1:
            stage_narrow(first_narrow, second_narrow, third_narrow, sender, sender_signal, device=0)
            install_narrow(receiver, receiver_signal, target_narrow, device=1)
        else:
            stage_wide(source_wide, sender, sender_signal, device=0)
            install_wide(receiver, receiver_signal, target_wide, device=1)


@pl.jit.host
def publish_attention(query: pl.Tensor[[QUERY_ROWS, COLUMNS], pl.BF16],
                      output: pl.Tensor[[NARROW_ROWS, COLUMNS], pl.BF16],
                      target_query: pl.InOut[pl.Tensor[[QUERY_ROWS, COLUMNS], pl.BF16]],
                      target_output: pl.InOut[pl.Tensor[[NARROW_ROWS, COLUMNS], pl.BF16]]):
    data = pld.alloc_window_buffer(WINDOW_BYTES)
    signal = pld.alloc_window_buffer([2, 1], dtype=pl.INT32)
    sender = pld.window(data, [WINDOW_ROWS, COLUMNS], dtype=pl.BF16)
    receiver = pld.window(data, [WINDOW_ROWS, COLUMNS], dtype=pl.BF16)
    sender_ready = pld.window(signal, [2, 1], dtype=pl.INT32)
    receiver_ready = pld.window(signal, [2, 1], dtype=pl.INT32)
    stage_attention(query, output, sender, sender_ready, device=0)
    install_attention(receiver, receiver_ready, target_query, target_output, device=1)


def compile_attention_publication(config):
    import torch

    q = torch.empty((QUERY_ROWS, COLUMNS), dtype=torch.bfloat16, device="meta")
    o = torch.empty((NARROW_ROWS, COLUMNS), dtype=torch.bfloat16, device="meta")
    return publish_attention.compile(q, o, q, o, config=config)


def attention_views(attention_pair):
    from pypto.runtime.task_interface import DataType

    views = []
    for (source, target, src_offset), rows in zip(attention_pair, (QUERY_ROWS, NARROW_ROWS), strict=True):
        shape = rows, COLUMNS
        views.append((source.buffer.tensor(shape, DataType.BFLOAT16, byte_offset=src_offset),
                      target.buffer.tensor(shape, DataType.BFLOAT16)))
    (q, target_q), (o, target_o) = views
    return q, o, target_q, target_o


def stage_attention_publication(worker, program, attention_pair, config):
    worker.run(program, *attention_views(attention_pair), config=config)


def compile_grouped_publication(config):
    import torch

    wide = torch.empty((MAX_ROWS, COLUMNS), dtype=torch.bfloat16, device="meta")
    narrow = torch.empty((NARROW_ROWS, COLUMNS), dtype=torch.bfloat16, device="meta")
    group = torch.empty((GROUP_ROWS, COLUMNS), dtype=torch.bfloat16, device="meta")
    query = torch.empty((QUERY_ROWS, COLUMNS), dtype=torch.bfloat16, device="meta")
    state = torch.empty(RECORD_SHAPE, dtype=torch.float32, device="meta")
    snapshot = torch.empty(HISTORY_SHAPE, dtype=torch.float32, device="meta")
    return publish_shared.compile(wide, wide, narrow, narrow, narrow, group,
                                  query, narrow, query, narrow, state, snapshot, snapshot, snapshot,
                                  0, 0, config=config)


def stage_grouped_publication(worker, program, regions, attention_pair, history, config):
    from pypto.runtime.task_interface import DataType

    wide, narrow = [], []
    for elements, source, dest, src_offset, dst_offset in regions:
        rows, remainder = divmod(elements, COLUMNS)
        if remainder or rows not in (MAX_ROWS, NARROW_ROWS):
            raise ValueError("unsupported TP2 publication slice")
        shape = rows, COLUMNS
        view = source.buffer.tensor(shape, DataType.BFLOAT16, byte_offset=src_offset)
        if rows == MAX_ROWS:
            wide.append((view, dest.buffer.tensor(shape, DataType.BFLOAT16, byte_offset=dst_offset)))
        else:
            narrow.append((view, dest, dst_offset))
    if not wide or not narrow or len(narrow) % 3:
        raise ValueError("grouped publication requires wide slices and triples of narrow slices")
    groups = []
    step_bytes = NARROW_ROWS * COLUMNS * 2
    for start in range(0, len(narrow), 3):
        group = narrow[start:start + 3]
        _, dest, offset = group[0]
        if any(target is not dest or dst_offset != offset + i * step_bytes
               for i, (_, target, dst_offset) in enumerate(group)):
            raise ValueError("grouped publication requires consecutive target slices")
        output = dest.buffer.tensor((GROUP_ROWS, COLUMNS), DataType.BFLOAT16, byte_offset=offset)
        groups.append((*[view for view, _, _ in group], output))
    tail = attention_views(attention_pair)
    # Other modes bind real weight slices without accessing them.
    for pair in wide:
        worker.run(program, *pair, *groups[0], *tail, *history, 0, 0, config=config)
    for group in groups:
        worker.run(program, *wide[0], *group, *tail, *history, 1, 0, config=config)
    worker.run(program, *wide[0], *groups[0], *tail, *history, 2, 0, config=config)


def gather_grouped_history(worker, program, banks, history, slot, config):
    from pypto.runtime.task_interface import DataType

    def view(bank, rank, rows, offset=0):
        return banks[bank].shards[rank].buffer.tensor((rows, COLUMNS), DataType.BFLOAT16, byte_offset=offset)

    # Mode 3 only accesses the FP32 state. Bind existing BF16 views for the other branches.
    wide = (view(0, 0, MAX_ROWS), view(0, 1, MAX_ROWS))
    layer_bytes = NARROW_ROWS * COLUMNS * 2
    narrow = tuple(view(1, 0, NARROW_ROWS, i * layer_bytes) for i in range(3))
    output = view(1, 1, GROUP_ROWS)
    tail = (view(9, 0, QUERY_ROWS), view(14, 0, NARROW_ROWS),
            view(9, 1, QUERY_ROWS), view(14, 1, NARROW_ROWS))
    worker.run(program, *wide, *narrow, output, *tail, *history, 3, slot, config=config)
