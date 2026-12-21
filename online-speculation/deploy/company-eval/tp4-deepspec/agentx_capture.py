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


def prepare_overlay(root):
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
