"""AgentX trace capture at the client timing boundary and a lightweight host sampler."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from urllib.request import build_opener, ProxyHandler


def metrics(url):
    with build_opener(ProxyHandler({})).open(url + "/metrics", timeout=5) as response:
        return json.load(response)


TREE_DRAINS = []
DATASET_CLIENT = None
PROGRESS = dict(completed=0, output_tokens=0, errors=0, cancelled=0, overflow=0, missing_output=0)
LAST_PROGRESS = 0.0


def atomic_json(path, data):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(data, separators=(',', ':')) + '\n')
    pending.replace(path)


def capture_dataset_client(metadata):
    global DATASET_CLIENT
    DATASET_CLIENT = metadata


def capture_request(message):
    """Lightweight record-manager receipt; no token text, at most one write per 10s."""
    global LAST_PROGRESS
    phase = message.metadata.benchmark_phase
    if getattr(phase, 'value', phase) != 'profiling':
        return
    if getattr(message.metadata, 'context_overflow_skip', False):
        PROGRESS['overflow'] += 1
    elif getattr(message.metadata, 'was_cancelled', False):
        PROGRESS['cancelled'] += 1
    elif message.error:
        PROGRESS['errors'] += 1
    else:
        values = [r.metrics.get('output_sequence_length') for r in message.records
                  if getattr(r, 'record_type', None) == 'metric_records']
        if len(values) == 1 and isinstance(values[0], (int, float)):
            PROGRESS['completed'] += 1
            PROGRESS['output_tokens'] += int(values[0])
        else:
            PROGRESS['missing_output'] += 1
    now = time.monotonic()
    if now - LAST_PROGRESS >= 10 or PROGRESS['completed'] == 4198:
        atomic_json(Path(os.environ['AGENTX_CAPTURE_DIR']) / 'request-progress.json',
                    dict(PROGRESS, updated_ns=time.time_ns()))
        LAST_PROGRESS = now


def capture_phase(boundary):
    """Called synchronously by AIPerf before profiling sends and after its drain."""
    cell = Path(os.environ["AGENTX_CAPTURE_DIR"])
    before = time.time_ns()
    payload = metrics(os.environ["AGENTX_CAPTURE_URL"])
    after = time.time_ns()
    payload["_agentx_capture"] = {
        "boundary": "profiling_start" if boundary == "before" else "profiling_end_after_client_drain",
        "boundary_ns": after if boundary == "before" else before,
        "scrape_start_ns": before, "scrape_end_ns": after,
    }
    path = cell / f"metrics-{boundary}.txt"
    if path.exists():
        raise RuntimeError(f"Duplicate formal profiling boundary: {path}")
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    pending.replace(path)
    if boundary == "after":
        with (cell / "tree-drains.jsonl").open("w") as stream:
            for entry in TREE_DRAINS:
                stream.write(json.dumps(entry, separators=(",", ":")) + "\n")


def capture_tree(root_correlation_id):
    """Buffer actual lane release timestamps; write once outside measurement."""
    TREE_DRAINS.append({"root_correlation_id": root_correlation_id, "time_ns": time.time_ns()})
    if os.getenv('AGENTX_FIXED32_LIVE') == '1':
        atomic_json(Path(os.environ['AGENTX_CAPTURE_DIR']) / 'tree-progress.json',
                    {'drained': len(TREE_DRAINS), 'events': TREE_DRAINS})


def freeze_fixed_trees(source, uses_tree_registry):
    """Freeze and verify the initial 32 timestamped trees before any profile credit."""
    if not uses_tree_registry:
        raise RuntimeError("Fixed-tree replay requires the session-tree registry")
    trajectories = source.trajectories
    if len(trajectories) != 32 or len({t.conversation_id for t in trajectories}) != 32:
        raise RuntimeError("Expected 32 distinct root trajectories")
    if DATASET_CLIENT is None:
        raise RuntimeError('Missing data-access metadata for fixed-tree output-token validation')
    from aiperf.dataset.memory_map_utils import MemoryMapDatasetClient, max_tokens_from_wire_payload
    trees = []
    session_ids = set()
    for lane, trajectory in enumerate(trajectories):
        root = trajectory.conversation_id
        snapshot = trajectory.snapshot
        if snapshot is None or trajectory.start_turn_index != 0:
            raise RuntimeError(f"Fixed-tree lane {lane} did not start at turn zero")
        if not any(state.conversation_id == root and state.next_turn_index == 0 for state in snapshot.states):
            raise RuntimeError(f"Fixed-tree lane {lane} has no root at turn zero")
        if any(state.next_turn_index != 0 or state.warmup_turn_index is not None for state in snapshot.states):
            raise RuntimeError(f"Fixed-tree lane {lane} would skip or warm up a request")
        sessions = [{"id": cid, "requests": len(source.get_metadata(cid).turns)}
                    for cid in sorted(source._collect_trace_conversation_ids(root))]
        for session in sessions:
            cid = session['id']
            if cid in session_ids or any(t.no_request for t in source.get_metadata(cid).turns):
                raise RuntimeError(f'Unexpected repeated or virtual session in fixed tree: {cid}')
            session_ids.add(cid)
        trees.append({"lane": lane, "root": root, "sessions": sessions})
    path = Path(os.environ["AGENTX_CAPTURE_DIR"]) / "fixed-trees.json"
    if path.is_file():
        frozen = json.loads(path.read_text())
        topology = [dict(lane=t['lane'], root=t['root'], sessions=[dict(id=s['id'], requests=s['requests'])
                    for s in t['sessions']]) for t in frozen['trees']]
        if topology != trees or frozen.get('output_tokens') != 4072677:
            raise RuntimeError('Fixed cohort changed between configuration and profiling')
        return
    with MemoryMapDatasetClient(DATASET_CLIENT.data_file_path, DATASET_CLIENT.index_file_path) as client:
        for tree in trees:
            for session in tree['sessions']:
                cid = session['id']
                if cid in client.index.payload_offsets:
                    offsets = client.index.payload_offsets[cid]
                    lengths = [row.max_tokens if row.max_tokens is not None else client.get_payload_turn(cid, i).max_tokens
                               for i, row in enumerate(offsets)]
                else:
                    turns = client.get_conversation(cid).turns
                    lengths = [turn.max_tokens if turn.max_tokens is not None else max_tokens_from_wire_payload(turn.raw_payload)
                               for turn in turns]
                if len(lengths) != session['requests'] or any(type(v) is not int or v <= 0 for v in lengths):
                    raise RuntimeError(f'Cannot verify requested output lengths for {cid}')
                session['output_lengths'] = lengths
    manifest = {
        "roots": len(trees),
        "children": sum(len(tree["sessions"])-1 for tree in trees),
        "requests": sum(session["requests"] for tree in trees for session in tree["sessions"]),
        "output_tokens": sum(sum(session['output_lengths']) for tree in trees for session in tree['sessions']),
        "trees": trees,
    }
    if (manifest["roots"], manifest["children"], manifest["requests"], manifest['output_tokens']) != (32, 187, 4198, 4072677):
        atomic_json(path.with_name('rejected-fixed-trees.json'), manifest)
        raise RuntimeError(f"Fixed cohort differs from published 32/187/4198/4072677: {manifest['roots']}/{manifest['children']}/{manifest['requests']}/{manifest['output_tokens']}")
    expected = os.getenv("AGENTX_FIXED32_EXPECTED")
    if expected and json.loads(Path(expected).read_text()) != manifest:
        raise RuntimeError("Fixed-tree manifest differs from the first backend")
    atomic_json(path, manifest)
    print("Fixed cohort verified: 32 roots, 187 children, 4198 requests, 4072677 expected output tokens", flush=True)


def fixed_tree_drained():
    roots = [entry["root_correlation_id"] for entry in TREE_DRAINS]
    if len(set(roots)) != len(roots) or len(roots) > 32:
        raise RuntimeError("Duplicate or unexpected fixed-tree drain")
    return len(roots) == 32


def prepare_overlay(root, *, fixed32=False):
    """Make a temporary client-only source overlay; do not modify the installed AIPerf."""
    from importlib.metadata import version
    if version("aiperf") != "0.13.0":
        raise RuntimeError("AgentX capture hooks require AIPerf 0.13.0")
    origin = Path(importlib.util.find_spec("aiperf").origin).parent
    target = root / "aiperf"
    shutil.copytree(origin, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(__file__, root / "agentx_capture_hook.py")
    runner = target / "timing/phase/runner.py"
    text = runner.read_text()
    start = '''    def _capture_baseline_boundary(self, phase_id: str, kind: BaselineKind) -> int:
        boundary_ns = time.time_ns()
'''
    end = '''    ) -> int:
        boundary_ns = time.time_ns()
        await self._publish_phase_baseline_request(phase_id, kind)
'''
    assert text.count(start) == 1 and text.count(end) == 1, "AIPerf phase boundary changed"
    text = text.replace(start, '''    def _capture_baseline_boundary(self, phase_id: str, kind: BaselineKind) -> int:
        if self._config.phase == CreditPhase.PROFILING:
            from agentx_capture_hook import capture_phase
            capture_phase("before")
        boundary_ns = time.time_ns()
''', 1)
    text = text.replace(end, '''    ) -> int:
        boundary_ns = time.time_ns()
        if self._config.phase == CreditPhase.PROFILING:
            from agentx_capture_hook import capture_phase
            capture_phase("after")
        await self._publish_phase_baseline_request(phase_id, kind)
''', 1)
    runner.write_text(text)
    strategy = target / "timing/strategies/agentic_replay.py"
    text = strategy.read_text()
    anchor = "        self.credit_issuer.replay_gate.close_root(root_corr)\n"
    assert text.count(anchor) == 1, "AIPerf tree drain callback changed"
    text = text.replace(anchor, '''        if self.config.phase == CreditPhase.PROFILING:
            from agentx_capture_hook import capture_tree
            capture_tree(root_corr)
''' + anchor, 1)
    if fixed32:
        # AIPerf 0.13.0 synthesizes an AGENTIC_REPLAY warmup independently
        # of the CLI warmup-request-count flag (which rejects zero). Remove
        # only that phase in the private fixed-tree client overlay.
        timing_config = target / 'timing/config.py'
        config_text = timing_config.read_text()
        auto_warmup = """        if agentic:
            agentic_warmup = _build_agentic_warmup_config(profiling_phases[0])
            if agentic_warmup is not None:
                configs.append(agentic_warmup)
"""
        if config_text.count(auto_warmup) != 1:
            raise RuntimeError('AIPerf agentic auto-warmup configuration changed')
        timing_config.write_text(config_text.replace(auto_warmup,
            '        # Fixed-tree replay starts directly at profiling; no priming requests.\n', 1))
        manager = target / 'timing/manager.py'
        manager_text = manager.read_text()
        dataset_anchor = '        self._dataset_metadata = message.metadata\n'
        if manager_text.count(dataset_anchor) != 1:
            raise RuntimeError('AIPerf dataset notification hook changed')
        manager_text = manager_text.replace(dataset_anchor, dataset_anchor +
            '        from agentx_capture_hook import capture_dataset_client\n'
            '        capture_dataset_client(message.client_metadata)\n', 1)
        setup_anchor = '        await self._phase_orchestrator.initialize()\n'
        if manager_text.count(setup_anchor) != 1:
            raise RuntimeError('AIPerf phase configuration hook changed')
        manager.write_text(manager_text.replace(setup_anchor,
            '        if [phase.phase_kind for phase in self.config.phase_configs] != ["profiling"]:\n'
            '            raise RuntimeError("Fixed-tree replay requires exactly one profiling phase and zero warmup phases")\n'
            '        from agentx_capture_hook import freeze_fixed_trees\n'
            '        freeze_fixed_trees(self._phase_orchestrator.conversation_source,\n'
            '                           self._phase_orchestrator._session_tree_registry is not None)\n' + setup_anchor, 1))
        records = target / 'records/records_manager.py'
        records_text = records.read_text()
        record_anchor = '        phase = message.metadata.benchmark_phase\n'
        if records_text.count(record_anchor) != 1:
            raise RuntimeError('AIPerf request progress hook changed')
        records.write_text(records_text.replace(record_anchor, record_anchor +
            '        from agentx_capture_hook import capture_request\n'
            '        capture_request(message)\n', 1))
        setup = """        if self.config.phase == CreditPhase.PROFILING:
            for trajectory in self.conversation_source.trajectories:
"""
        recycle = "        self.scheduler.schedule_later(0.0, self._dispatch_recycled_on_lane(lane))\n"
        if text.count(setup) != 1 or text.count(recycle) != 1:
            raise RuntimeError("AIPerf fixed-tree control flow changed")
        text = text.replace(setup, """        if self.config.phase == CreditPhase.PROFILING:
            from agentx_capture_hook import freeze_fixed_trees
            freeze_fixed_trees(self.conversation_source, self._has_tree_registry)
            for trajectory in self.conversation_source.trajectories:
""", 1)
        text = text.replace(recycle, """        if self.config.phase == CreditPhase.PROFILING:
            from agentx_capture_hook import fixed_tree_drained
            if fixed_tree_drained():
                self.credit_issuer.stop_issuing()
                self.credit_issuer.signal_sending_complete()
            return
""" + recycle, 1)
    strategy.write_text(text)


def sample_host(cell, url, cards, npu_smi):
    from kv_audit import hbm_snapshot

    before = cell / "metrics-before.txt"
    receipt = cell / "validation.json"
    if receipt.is_file() and json.loads(receipt.read_text()).get("valid"):
        return
    previous = before.stat().st_mtime_ns if before.is_file() else None
    while not before.is_file() or before.stat().st_mtime_ns == previous:
        time.sleep(1)
    if (cell / "metrics-after.txt").is_file():
        return
    with (cell / "runtime-samples.jsonl").open("w", buffering=1) as stream:
        while not (cell / "metrics-after.txt").is_file():
            started = time.monotonic()
            try:
                data = metrics(url)
                scheduler = data["scheduler"]
                cache = data["tp4"]["cache"]
                snapshot = {"time": time.time(), "active": scheduler["active"], "queued": scheduler["queued"],
                            "kv_admitted_tokens": cache.get("admitted_pages", 0) * 128,
                            "kv_admission_budget_tokens": cache.get("admission_budget_pages", 0) * 128}
                result = subprocess.run([npu_smi, "info"], capture_output=True, text=True, timeout=5, check=True)
                snapshot["hbm_mib"] = {card: values["used_mb"] for card, values in
                                       hbm_snapshot(result.stdout, set(cards)).items()}
                stream.write(json.dumps(snapshot, separators=(",", ":")) + "\n")
            except (OSError, ValueError, subprocess.SubprocessError, KeyError) as exc:
                stream.write(json.dumps({"time": time.time(), "sample_error": type(exc).__name__}) + "\n")
            time.sleep(max(0, 10 - (time.monotonic() - started)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cell", type=Path)
    parser.add_argument("url")
    parser.add_argument("cards")
    parser.add_argument("npu_smi")
    args = parser.parse_args()
    sample_host(args.cell, args.url, args.cards.split(","), args.npu_smi)
