"""Validate full last-4 layout offsets and the unchanged rank-1 transfer."""

from math import prod
from types import SimpleNamespace

import torch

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
