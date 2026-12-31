"""Use the adapted AIPerf tree unchanged except for profiling time boundaries."""
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys

import aiperf


def run():
    case = Path(os.environ["AGENTX_CAPTURE_DIR"])
    if importlib.metadata.version("aiperf") != "0.13.0":
        raise ValueError("AIPerf version")
    package = Path(aiperf.__file__).resolve().parent
    local_bridge = package != Path("/eval/adapter/aiperf")
    overlay = case / "overlay"
    shutil.copytree(package, overlay / "aiperf", ignore=shutil.ignore_patterns("__pycache__"))
    if local_bridge:
        import pace_bridge
        pace_bridge.install(overlay / "aiperf")
    runner = overlay / "aiperf/timing/phase/runner.py"
    source = runner.read_text()
    for name, anchor in (
        ("before", "    def _capture_baseline_boundary(self, phase_id: str, kind: BaselineKind) -> int:\n"),
        ("after", "        boundary_ns = time.time_ns()\n        await self._publish_phase_baseline_request(phase_id, kind)"),
    ):
        if source.count(anchor) != 1:
            raise ValueError("AIPerf profiling hook changed")
        hook = ("        if self._config.phase == CreditPhase.PROFILING:\n"
                "            from agentx_capture import capture_phase\n"
                f"            capture_phase('{name}')\n")
        replacement = anchor + hook if name == "before" else hook + anchor
        source = source.replace(anchor, replacement)
    compile(source, str(runner), "exec")
    runner.write_text(source)
    os.environ["PYTHONPATH"] = str(overlay) + ":/eval/adapter:/eval"
    if "--verify" in sys.argv:
        return
    command = [sys.executable, "-B", "-m", "aiperf", "profile",
               "--url", os.environ["AGENTX_CAPTURE_URL"], "--model", "Qwen3.8-27B-PyPTO",
               "--tokenizer", "/model", "--endpoint-type", "chat", "--streaming",
               "--use-server-token-count", "--extra-inputs", "ignore_eos:true",
               "--cache-bust", "first_turn_prefix", "--random-seed", "20260707",
               "--ui", "simple", "--workers-max", "8", "--export-level", "records",
               "--scenario", "inferencex-agentx-mvp", "--public-dataset",
               "semianalysis_cc_traces_weka_062126_256k", "--concurrency", "64",
               "--benchmark-duration", "3600", "--benchmark-grace-period", "300",
               "--max-context-length", "262144", "--request-timeout-seconds", "7200",
               "--no-gpu-telemetry", "--no-server-metrics", "--record-processors", "1",
               "--artifact-dir", str(case / "artifacts")]
    subprocess.run(command, check=True)


if __name__ == "__main__":
    run()
