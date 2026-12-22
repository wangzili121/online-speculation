"""Pinned AIPerf integration tests. Run with AIPerf 0.13.0 on PYTHONPATH."""
import ast
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import agentx_capture


def local_method(path, class_name, method_name, namespace):
    """Execute the actual overlay method with the network/service edges mocked."""
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    method = next(n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and n.name == method_name)
    method.decorator_list = []
    unit = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), method], type_ignores=[])
    exec(compile(ast.fix_missing_locations(unit), str(path), 'exec'), namespace)
    return namespace[method_name]


def verify_overlay(fixed):
    from aiperf.common.enums import CacheBustTarget, CreditPhase
    from aiperf.config.flags.cli_config import CLIConfig
    from aiperf.config.phases import ConcurrencyPhase
    from aiperf.plugin.enums import TimingMode
    from aiperf.timing.config import TimingConfig
    from pydantic import ValidationError
    import agentx_capture_hook as hook
    import time

    # Zero is not a supported value for this CLI flag in 0.13.0.
    try:
        CLIConfig(warmup_request_count=0)
    except ValidationError as exc:
        assert any(e['loc'] == ('warmup_request_count',) for e in exc.errors()), exc
    else:
        raise AssertionError('AIPerf unexpectedly accepts a zero warmup request limit')

    phase = ConcurrencyPhase(type='concurrency', name='profiling', kind='profiling',
                             concurrency=32, duration=172800 if fixed else 1800,
                             timing_mode=TimingMode.AGENTIC_REPLAY,
                             trajectory_start_min_ratio=0, trajectory_start_max_ratio=0)
    cfg = SimpleNamespace(phases=[phase], get_profiling_phases=lambda: [phase],
                          artifacts=SimpleNamespace(dir=Path.cwd()),
                          endpoint=SimpleNamespace(urls=['http://localhost:12345'], url_strategy='round_robin'),
                          get_default_dataset=lambda: None,
                          get_cache_bust_target=lambda: CacheBustTarget.FIRST_TURN_PREFIX)
    timing = TimingConfig.from_run(SimpleNamespace(cfg=cfg, random_seed=20260707))
    expected = [CreditPhase.PROFILING] if fixed else [CreditPhase.WARMUP, CreditPhase.PROFILING]
    assert [p.phase for p in timing.phase_configs] == expected
    assert timing.phase_configs[-1].timing_mode == TimingMode.AGENTIC_REPLAY
    assert timing.phase_configs[-1].concurrency == 32
    if not fixed:
        assert timing.phase_configs[0].total_expected_requests == 32
        print('Official: synthesized WARMUP + PROFILING, unchanged')
        return

    origin = Path(importlib.util.find_spec('aiperf').origin).parent
    events = []
    with tempfile.TemporaryDirectory(prefix='agentx-cold-hooks-') as folder, patch.dict(os.environ, {
            'AGENTX_CAPTURE_DIR': folder, 'AGENTX_CAPTURE_URL': 'http://mock'}):
        cell = Path(folder)
        # Synthetic full-size contract, with data access replacing the real 256K corpus.
        roots = [f'root-{i}' for i in range(32)]
        sessions = {root: [root] for root in roots}
        for i in range(187):
            sessions[roots[i % 32]].append(f'child-{i}')
        ids = [cid for group in sessions.values() for cid in group]
        offsets = {cid: [SimpleNamespace(max_tokens=970) for _ in range(19 + (i < 37))]
                   for i, cid in enumerate(ids)}
        offsets[ids[0]][0].max_tokens += 617
        source = SimpleNamespace(
            trajectories=[SimpleNamespace(conversation_id=root, start_turn_index=0,
                snapshot=SimpleNamespace(states=[SimpleNamespace(conversation_id=root,
                    next_turn_index=0, warmup_turn_index=None)])) for root in roots],
            _collect_trace_conversation_ids=lambda root: sessions[root],
            get_metadata=lambda cid: SimpleNamespace(turns=[SimpleNamespace(no_request=False)] * len(offsets[cid])))
        mock_map = Mock()
        mock_map.__enter__ = Mock(return_value=SimpleNamespace(index=SimpleNamespace(payload_offsets=offsets)))
        mock_map.__exit__ = Mock(return_value=False)
        memory_module = ModuleType('aiperf.dataset.memory_map_utils')
        memory_module.MemoryMapDatasetClient = Mock(return_value=mock_map)
        memory_module.max_tokens_from_wire_payload = Mock()
        hook.DATASET_CLIENT = SimpleNamespace(data_file_path='fake', index_file_path='fake')

        # Exercise manager's actual pre-initialize freeze hook with a transport stub.
        orchestrator = SimpleNamespace(conversation_source=source, _session_tree_registry=object(),
                                       initialize=AsyncMock(side_effect=lambda: events.append('initialize')))
        manager = SimpleNamespace(config=timing, _dataset_failed_event=Mock(is_set=lambda: False),
                                  _dataset_metadata=object(), run=SimpleNamespace(cfg=cfg),
                                  service_id='mock', phase_publisher=None, sticky_router=None,
                                  info=Mock(), debug=Mock(), _wait_for_dataset_or_failure=AsyncMock())
        namespace = dict(PhaseOrchestrator=Mock(return_value=orchestrator),
                         prepare_endpoint_control_hooks=Mock(), auth_headers_for_endpoint=Mock())
        configure = local_method(origin/'timing/manager.py', 'TimingManager', '_profile_configure_command', namespace)
        actual_freeze = hook.freeze_fixed_trees
        def freeze_trees(*args):
            actual_freeze(*args)
            events.append('freeze')
        with patch.dict(sys.modules, {'aiperf.dataset.memory_map_utils': memory_module}), \
                patch.object(hook, 'freeze_fixed_trees', side_effect=freeze_trees) as freeze:
            asyncio.run(configure(manager, None))
            freeze.assert_called_once_with(source, True)
        assert events == ['freeze', 'initialize']
        manifest = json.loads((cell/'fixed-trees.json').read_text())
        assert [manifest[k] for k in ('roots', 'children', 'requests', 'output_tokens')] == [32, 187, 4198, 4072677]

        # Invoke both actual profiling boundaries and check the captured receipts.
        runner_path = origin/'timing/phase/runner.py'
        def execute_async(coroutine):
            asyncio.run(coroutine)
        runner = SimpleNamespace(_config=timing.phase_configs[0], execute_async=execute_async,
                                 _publish_phase_baseline_request=AsyncMock())
        namespace = dict(time=time, CreditPhase=CreditPhase)
        before = local_method(runner_path, 'PhaseRunner', '_capture_baseline_boundary', namespace)
        after = local_method(runner_path, 'PhaseRunner', '_capture_baseline_boundary_before_completion', namespace)
        with patch.object(hook, 'metrics', return_value={'scheduler': {'active': 0}}):
            before(runner, 'profiling', None)
            asyncio.run(after(runner, 'profiling', None))
        start = json.loads((cell/'metrics-before.txt').read_text())['_agentx_capture']
        end = json.loads((cell/'metrics-after.txt').read_text())['_agentx_capture']
        assert start['boundary'] == 'profiling_start' and start['boundary_ns'] <= end['boundary_ns']
        assert end['boundary'] == 'profiling_end_after_client_drain'
    print('Fixed: PROFILING only; freeze before initialize; both metrics snapshots written')


@unittest.skipUnless(importlib.util.find_spec('aiperf'), 'Requires the pinned AIPerf 0.13.0 package')
class ColdAgentXTests(unittest.TestCase):
    def test_official_and_fixed_phase_plans(self):
        for fixed in (False, True):
            with self.subTest(fixed=fixed), tempfile.TemporaryDirectory() as folder:
                agentx_capture.prepare_overlay(Path(folder), fixed32=fixed)
                env = dict(os.environ, PYTHONPATH=os.pathsep.join([folder, os.environ.get('PYTHONPATH', '')]))
                subprocess.run([sys.executable, str(Path(__file__).resolve()), '--verify-overlay', str(int(fixed))],
                               env=env, check=True)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--verify-overlay':
        verify_overlay(sys.argv[2] == '1')
    else:
        unittest.main()
