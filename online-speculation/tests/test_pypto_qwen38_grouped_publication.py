"""Validate full last-4 layout offsets and the unchanged rank-1 transfer."""

from math import prod
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from blockspec.pypto_qwen38.oneserving_tp2_online import TP2Online
from blockspec.pypto_qwen38.tp2_suffix_publication import SuffixPublicationPrograms, suffix_publication_plan
from blockspec.pypto_qwen38.training_flat import FlatLayout
from blockspec.pypto_qwen38.training_gdn_reference import GDNShape
from blockspec.pypto_qwen38.training_graph import SuffixShape
from blockspec.pypto_qwen38.training_suffix_graph import SuffixGraph


def test_rank_zero_rows_and_rank_one_readback():
    graph = SuffixGraph(4, SuffixShape(block=16, context=512), GDNShape(rows=16))
    layout = FlatLayout(graph.parameters)
    plan = suffix_publication_plan(layout, set(range(15)))
    program = object.__new__(SuffixPublicationPrograms)
    program.plan = tuple(spec for spec in plan if spec.bank == 1)
    local_rows = program.local_row_copies(layout)
    shape = (3072, 5120)
    part_bytes = prod(shape) * 2
    assert [(bank, dims, dst) for bank, dims, _, dst in local_rows] == [
        (1, shape, slot * part_bytes) for slot in range(3)
    ]
    entries = {entry.parameter.name: entry for entry in layout.entries}
    for spec, (_, _, source, _) in zip(program.plan, local_rows, strict=True):
        assert entries[spec.name].parameter.layer == 60 + spec.slot
        assert source == entries[spec.name].offset * 2

    host = torch.empty((2, 3 * shape[0], shape[1]), dtype=torch.bfloat16)
    calls = []
    worker = SimpleNamespace(copy_from=lambda *args, **kwargs: calls.append((args, kwargs)))
    base = 0x64000
    source = SimpleNamespace(data_ptr=base)
    program.readback(worker, layout, (source,), {}, [None, host], (), local_banks=(1,))
    assert calls == [((host[1].data_ptr() + dst, base, part_bytes), {"src_offset": start + part_bytes})
                     for _, _, start, dst in local_rows]
    calls.clear()
    program.readback(worker, layout, (source,), {}, [None, host], ())
    assert calls == [((host[rank].data_ptr() + dst, base, part_bytes), {"src_offset": start + rank * part_bytes})
                     for _, _, start, dst in local_rows for rank in range(2)]

    calls.clear()
    program.readback(worker, layout, (source,), {}, [None, host], (),
                     local_banks=(1,), peer_banks=(1,))
    assert not calls


def test_peer_publication_groups_only_inactive_rank_one_slices():
    graph = SuffixGraph(4, SuffixShape(block=16, context=512), GDNShape(rows=16))
    layout = FlatLayout(graph.parameters)
    learned = object.__new__(TP2Online)
    learned.layers = (60, 61, 62, 63)
    z_shape = (3072, 5120)
    z_bytes = prod(z_shape) * 2
    learned.local_rows = tuple((1, z_shape, layer * 2 * z_bytes, layer * z_bytes) for layer in range(3))
    learned.local_banks = (0, 2)
    learned.peer_transfer = "grouped"
    learned.publication_reuses_execution = False
    learned.config = None
    planned = object.__new__(SuffixPublicationPrograms)
    planned.plan = tuple(spec for spec in suffix_publication_plan(layout, set(range(15)))
                         if spec.bank in (0, 2, 9, 14))
    learned.publication = planned

    def buffer(pointer):
        def view(shape, _dtype, *, byte_offset=0):
            return pointer, byte_offset, shape
        return SimpleNamespace(data_ptr=pointer, buffer=SimpleNamespace(tensor=view))

    learned.updated = [SimpleNamespace(shards=(None, buffer(500))), SimpleNamespace(shards=(None, buffer(600))),
                       SimpleNamespace(shards=(None, buffer(700)))]
    learned.updated.extend([None] * 12)
    learned.updated[9] = SimpleNamespace(shards=(None, buffer(800)))
    learned.updated[14] = SimpleNamespace(shards=(None, buffer(900)))
    learned.inputs = {f"l{layer}_recurrent_history": f"snapshot-{layer}" for layer in learned.layers[:-1]}
    learned.runner = SimpleNamespace(suffix=[1], resident=(None, "gdn"))
    history = ("gdn", *learned.inputs.values())
    calls = []
    learned.worker = SimpleNamespace(run=lambda *args, config: calls.append(args))
    destinations = {0: SimpleNamespace(base=100, offset=64, tensor=buffer(100)),
                    2: SimpleNamespace(base=200, offset=128, tensor=buffer(200)),
                    14: SimpleNamespace(base=400, offset=512, tensor=buffer(400))}
    source = buffer(300)
    learned.stage_peer_publication(layout, source, destinations)
    assert learned.peer_banks == (0, 1, 2, 9, 14)
    from blockspec.pypto_qwen38.tp2_grouped_publication import COLUMNS, GROUP_ROWS, MAX_ROWS, NARROW_ROWS, QUERY_ROWS

    wide_shape = (MAX_ROWS, COLUMNS)
    narrow_shape = (NARROW_ROWS, COLUMNS)
    group_shape = (GROUP_ROWS, COLUMNS)
    wide_bytes = MAX_ROWS * COLUMNS * 2
    pairs = [((100, 64 + (3 + layer) * wide_bytes, wide_shape),
              (500, layer * wide_bytes, wide_shape)) for layer in range(3)]
    z = (*((300, start + z_bytes, narrow_shape) for _, _, start, _ in learned.local_rows),
         (600, 0, group_shape))
    out = (*((200, 128 + (3 + layer) * z_bytes, narrow_shape) for layer in range(3)),
           (700, 0, group_shape))
    query_spec = next(spec for spec in planned.plan if spec.bank == 9)
    direct = next(entry for entry in layout.entries if entry.parameter.name == query_spec.name)
    q_shape = (QUERY_ROWS, COLUMNS)
    tail = ((300, direct.offset * 2 + prod(q_shape) * 2, q_shape),
            (400, 512 + z_bytes, narrow_shape),
            (800, 0, q_shape), (900, 0, narrow_shape))
    normal = [("grouped", *pair, *z, *tail, *history, 0, 0) for pair in pairs] + [
        ("grouped", *pairs[0], *group, *tail, *history, 1, 0) for group in (z, out)]
    assert calls == normal + [("grouped", *pairs[0], *z, *tail, *history, 2, 0)]
    learned.runner.suffix = learned.updated
    with pytest.raises(RuntimeError, match="inactive"):
        learned.stage_peer_publication(layout, source, destinations)



def test_history_gather_uses_publication_window_in_reverse():
    from blockspec.pypto_qwen38.tp2_grouped_publication import (
        COLUMNS, GROUP_ROWS, MAX_ROWS, NARROW_ROWS, QUERY_ROWS, gather_grouped_history,
    )

    def shard(bank, rank):
        return SimpleNamespace(buffer=SimpleNamespace(
            tensor=lambda shape, dtype, byte_offset: (bank, rank, shape, byte_offset)))

    banks = [SimpleNamespace(shards=(shard(bank, 0), shard(bank, 1))) for bank in range(15)]
    worker = SimpleNamespace(run=Mock())
    history = ("states", "layer60", "layer61", "layer62")
    gather_grouped_history(worker, "exchange", banks, history, 2, "config")
    worker.run.assert_called_once_with(
        "exchange", (0, 0, (MAX_ROWS, COLUMNS), 0), (0, 1, (MAX_ROWS, COLUMNS), 0),
        *((1, 0, (NARROW_ROWS, COLUMNS), i * NARROW_ROWS * COLUMNS * 2) for i in range(3)),
        (1, 1, (GROUP_ROWS, COLUMNS), 0),
        (9, 0, (QUERY_ROWS, COLUMNS), 0), (14, 0, (NARROW_ROWS, COLUMNS), 0),
        (9, 1, (QUERY_ROWS, COLUMNS), 0), (14, 1, (NARROW_ROWS, COLUMNS), 0),
        *history, 3, 2, config="config",
    )


def test_last_one_publication_writes_q_and_o_to_the_inactive_peer():
    from blockspec.pypto_qwen38.tp2_grouped_publication import COLUMNS, NARROW_ROWS, QUERY_ROWS
    from blockspec.pypto_qwen38.tp2_publication import PublicationPrograms, publication_plan

    graph = SuffixGraph(1, SuffixShape(block=16, context=512), GDNShape(rows=16))
    layout = FlatLayout(graph.parameters)
    publication = object.__new__(PublicationPrograms)
    publication.plan = publication_plan(layout, set(range(9, 15)))
    entries = {entry.parameter.name: entry for entry in layout.entries}
    q_offset = next(entries[name].offset * 2 for bank, name, *_ in publication.plan if bank == 9)

    def view_of(pointer):
        return SimpleNamespace(data_ptr=pointer, buffer=SimpleNamespace(
            tensor=lambda shape, dtype, byte_offset=0: (pointer, byte_offset, shape)))

    learner = object.__new__(TP2Online)
    learner.layers = (63,)
    learner.publication = publication
    learner.peer_transfer = "last-one"
    learner.worker = SimpleNamespace(run=Mock(), copy_from=Mock())
    learner.updated = [None] * 15
    for bank in (9, 14):
        learner.updated[bank] = SimpleNamespace(shards=(None, view_of(100 + bank)))
    learner.runner = SimpleNamespace(suffix=[])
    learner.config = "config"
    ordinary = view_of(500)
    destinations = {bank: view_of(200 + bank) for bank in (12, 13, 14)}
    learner.stage_peer_publication(layout, ordinary, destinations)
    q_shape, o_shape = (QUERY_ROWS, COLUMNS), (NARROW_ROWS, COLUMNS)
    learner.worker.run.assert_called_once_with(
        "last-one", (500, q_offset + prod(q_shape) * 2, q_shape), (214, prod(o_shape) * 2, o_shape),
        (109, 0, q_shape), (114, 0, o_shape), config="config",
    )

    host = [SimpleNamespace(data_ptr=lambda bank=bank: 1000 + bank, nbytes=32)
            for bank in range(15)]
    publication.readback(learner.worker, layout, (ordinary,), destinations,
                         host, (), local_banks=(9, 14), peer_banks=learner.peer_banks)
    assert [item.args[0] for item in learner.worker.copy_from.call_args_list] == [1010, 1011, 1012, 1013]
    learner.runner.suffix = learner.updated
    with pytest.raises(RuntimeError, match="inactive"):
        learner.stage_peer_publication(layout, ordinary, destinations)
