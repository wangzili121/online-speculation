"""Use the adapted AIPerf tree unchanged except for profiling time boundaries."""
import hashlib
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys

import aiperf


TOKENIZER = "co-agent-serving/Qwen3.8-27B"
DATASET = "semianalysisai/cc-traces-weka-062126-256k"


def seed_offline_cache(model, trace, hub):
    """Use the same snapshot layout as setup-aiperf.sh, in a private cache."""
    name = "models--" + TOKENIZER.replace("/", "--")
    revision = hashlib.sha256((model / "tokenizer.json").read_bytes()).hexdigest()
    snapshot = hub / name / "snapshots" / revision
    snapshot.mkdir(parents=True, exist_ok=True)
    for file in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        target = snapshot / file
        source = Path(__file__).resolve().parent / file if file == "tokenizer_config.json" else model / file
        if not target.exists():
            shutil.copyfile(source, target)
        if target.read_bytes() != source.read_bytes():
            raise ValueError("tokenizer cache mismatch: " + file)
    dataset = hub / ("datasets--" + DATASET.replace("/", "--"))
    source = dataset / "snapshots" / trace.parent.name / "traces.jsonl"
    source.parent.mkdir(parents=True, exist_ok=True)
    if not source.is_symlink():
        source.symlink_to(trace)
    if source.resolve(strict=True) != trace.resolve(strict=True):
        raise ValueError("dataset cache mismatch")
    for repo, rev in ((hub / name, revision), (dataset, trace.parent.name)):
        ref = repo / "refs/main"
        ref.parent.mkdir(exist_ok=True)
        if not ref.exists():
            ref.write_text(rev)
        if ref.read_text().strip() != rev:
            raise ValueError("offline cache revision mismatch")


def load_trace():
    # The raw pinned JSONL is sufficient even when the host has no prebuilt Arrow cache.
    from datasets import load_dataset
    return load_dataset("json", data_files=os.environ["TP4_AGENTX_TRACE"], split="train")


def verify_offline():
    from aiperf.common.tokenizer import Tokenizer
    from huggingface_hub import snapshot_download

    trace = Path(os.environ["TP4_AGENTX_TRACE"])
    seed_offline_cache(Path("/model"), trace, Path(os.environ["HF_HUB_CACHE"]))
    tokenizer = Tokenizer.from_pretrained(TOKENIZER)
    if not tokenizer.encode("def test():"):
        raise ValueError("tokenizer encode failed")
    snapshot = Path(snapshot_download(DATASET, repo_type="dataset", local_files_only=True))
    if (snapshot / "traces.jsonl").resolve(strict=True) != trace.resolve(strict=True):
        raise ValueError("AgentX snapshot mismatch")
    dataset = load_trace()
    if len(dataset) != 393:
        raise ValueError("AgentX dataset size")
    print("offline tokenizer OK, AgentX 393 roots", flush=True)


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
    loader = overlay / "aiperf/dataset/loader/base_hf_dataset.py"
    source = loader.read_text()
    anchor = "        return hf_load_dataset(\n"
    if source.count(anchor) != 1:
        raise ValueError("AIPerf dataset loader changed")
    source = source.replace(anchor,
        "        if self.hf_dataset_name == 'semianalysisai/cc-traces-weka-062126-256k':\n"
        "            from pace_client import load_trace\n"
        "            return load_trace()\n" + anchor)
    compile(source, str(loader), "exec")
    loader.write_text(source)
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
        verify_offline()
        return
    command = [sys.executable, "-B", "-m", "aiperf", "profile",
               "--url", os.environ["AGENTX_CAPTURE_URL"], "--model", "Qwen3.8-27B-PyPTO",
               "--tokenizer", TOKENIZER, "--endpoint-type", "chat", "--streaming",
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
