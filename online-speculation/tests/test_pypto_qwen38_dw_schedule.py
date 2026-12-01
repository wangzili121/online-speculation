"""Bound the measured dW schedule to its validated geometry and explicit overrides."""
import pytest
from blockspec.pypto_qwen38.training_graph import GraphBuilder, SuffixShape, Value
from blockspec.pypto_qwen38.training_gdn_reference import GDNShape
from blockspec.pypto_qwen38.training_suffix_graph import SuffixGraph


@pytest.mark.parametrize('columns', (10240, 12288))
@pytest.mark.parametrize('group', (None, 4, 16, 32))
def test_projection_dw_schedule_and_explicit_override(columns, group):
    graph = GraphBuilder()
    graph.nodes = []
    output = graph.mm(Value('dy', (16, columns)), Value('x', (16, 5120)),
                      transpose_a=True, transpose_b=False, gradient_weight=True, task_group=group)
    assert graph.nodes[-1].options['task_group'] == (32 if group is None else group)
    assert output.shape == (columns, 5120) and output.dtype == 'fp32'


@pytest.mark.parametrize('a,b,options', (
    ((32,10240), (32,5120), dict(transpose_a=True, transpose_b=False, gradient_weight=True)),
    ((16,6144), (16,5120), dict(transpose_a=True, transpose_b=False, gradient_weight=True)),
    ((16,10240), (16,2560), dict(transpose_a=True, transpose_b=False, gradient_weight=True)),
    ((32,10240), (32,5120), dict(transpose_a=True, transpose_b=False, gradient_weight=True, batches=2)),
    ((16,10240), (16,5120), dict(transpose_a=True, transpose_b=False)),
    ((16,5120), (10240,5120), {}),
    ((16,17408), (17408,5120), dict(transpose_b=False)),
))
def test_other_shapes_keep_default(a, b, options):
    graph = GraphBuilder()
    graph.nodes = []
    graph.mm(Value('a', a), Value('b', b), **options)
    assert 'task_group' not in graph.nodes[-1].options


def test_real_last4_retains_all_parameters_and_only_four_projection_schedules():
    graph = SuffixGraph(4, SuffixShape(block=16), GDNShape(rows=16))
    tuned = [n for n in graph.nodes if n.kind == 'linear' and n.options.get('task_group') == 32]
    assert len(tuned) == 4
    assert sorted(n.options['a_shape'][1] for n in tuned) == [10240]*3 + [12288]
    assert len(graph.parameters) == len(graph.gradients) == 33
    assert {p.name for p in graph.parameters} == set(graph.gradients)
    old = SuffixGraph(4)
    assert old.parameters == graph.parameters
    assert all(n.options.get('task_group', 16) == 16 for n in old.nodes if n.kind == 'linear')
