"""Run the pinned AgentX scenario and summarize the three TP4 services."""

import argparse
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

from prepare import write_json

ARMS = ("ar", "mtp3", "orthrus")
DATASET = "semianalysis_cc_traces_weka_062126_256k"
DATASET_REPO = "semianalysisai/cc-traces-weka-062126-256k"
DATASET_REVISION = "8fecd2fc56694469f758f0afbbb6335ad3043740"


def read_json(path):
    return json.loads(path.read_bytes())


def prepare_trace(path):
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    # Resolve the same alias as the scenario loader and populate its offline cache.
    snapshot = Path(snapshot_download(DATASET_REPO, repo_type="dataset", allow_patterns=["README.md"]))
    if snapshot.name != DATASET_REVISION:
        raise ValueError(f"AgentX dataset revision changed: {snapshot.name}")
    dataset = load_dataset(DATASET_REPO, split="train", trust_remote_code=False)
    if len(dataset) != 393:
        raise ValueError(f"Unexpected AgentX corpus size: {len(dataset)}")
    manifest = dict(repo=DATASET_REPO, revision=DATASET_REVISION,
                    fingerprint=dataset._fingerprint, rows=len(dataset))
    if path.exists() and read_json(path) != manifest:
        raise ValueError(f"The cached AgentX corpus differs from {path}")
    write_json(path, manifest)


def snapshot_metrics(url, cell, boundary):
    with urlopen(url + "/metrics", timeout=15) as response:
        (cell / f"metrics-{boundary}.txt").write_bytes(response.read())


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    read_json(args.trace)
    write_json(args.out / "deployment.json", read_json(args.deployment))
    write_json(args.out / "trace.json", read_json(args.trace))
    failed = []
    concurrency_values = tuple(map(int, args.concurrency.split(",")))
    if len(set(concurrency_values)) != len(concurrency_values) or any(c not in range(1, 9) for c in concurrency_values):
        raise ValueError("AgentX client concurrency must be distinct and within 1–8")
    for concurrency in concurrency_values:
        cell = args.out / f"c{concurrency}"
        cell.mkdir(exist_ok=False)
        command = [
            args.aiperf, "profile", "--scenario", "inferencex-agentx-mvp",
            "--url", args.url, "--model", "qwen38-tp4",
            "--tokenizer", "co-agent-serving/Qwen3.8-27B", "--endpoint-type", "chat",
            "--public-dataset", DATASET, "--concurrency", str(concurrency),
            "--max-context-length", "262144", "--random-seed", "20260707",
            "--use-server-token-count", "--streaming",
            "--extra-inputs", '{"ignore_eos":true,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}',
            "--cache-bust", "first_turn_prefix", "--benchmark-duration", str(args.duration),
            "--benchmark-grace-period", "900", "--agentic-warmup-grace-period", "900",
            "--request-timeout-seconds", "3600", "--wait-for-model-timeout", "0",
            "--no-gpu-telemetry", "--no-server-metrics", "--export-level", "records",
            "--record-processors", "1", "--artifact-dir", str(cell / "aiperf"),
        ]
        if args.duration < 900:
            command.extend(("--unsafe-override", "--num-dataset-entries", "8"))
        write_json(cell / "command.json", command)
        snapshot_metrics(args.url, cell, "before")
        with (cell / "client.log").open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        snapshot_metrics(args.url, cell, "after")
        profile = cell / "aiperf/profile_export_aiperf.json"
        data = read_json(profile) if profile.is_file() else {}
        metadata = data.get("metadata", {})
        completed = data.get("request_count", {}).get("avg") or 0
        valid = (result.returncode == 0 and completed > 0 and not data.get("was_cancelled")
                 and metadata.get("submission_valid") is True)
        write_json(cell / "validation.json", dict(
            valid=valid, smoke=args.duration < 900, returncode=result.returncode,
            completed=completed, submission_valid=metadata.get("submission_valid"),
            invalid_reasons=metadata.get("submission_invalid_reasons"), errors=data.get("error_summary"),
        ))
        print(f"AgentX C{concurrency}: completed={completed}, valid={valid}", flush=True)
        if not (result.returncode == 0 and completed > 0) or (args.duration >= 900 and not valid):
            failed.append(concurrency)
    if failed:
        raise SystemExit(f"Invalid AgentX cells: {failed}")


def summarize(root):
    deployments = {arm: read_json(root / arm / "deployment.json") for arm in ARMS}
    fields = ("host", "physical_cards", "tp", "dp", "pd_mode", "model_index_sha256",
              "tokenizer_sha256", "model_context", "max_active", "prefix_cache")
    for arm in ARMS:
        if any(deployments[arm][key] != deployments["ar"][key] for key in fields):
            raise ValueError(f"Unmatched AgentX deployment: {arm}")
    traces = {arm: read_json(root / arm / "trace.json") for arm in ARMS}
    if any(trace != traces["ar"] for trace in traces.values()):
        raise ValueError("AgentX services used different trace manifests")
    cells = {}
    for arm in ARMS:
        for cell in sorted((root / arm).glob("c[0-9]*")):
            receipt = read_json(cell / "validation.json")
            profile = cell / "aiperf/profile_export_aiperf.json"
            data = read_json(profile) if profile.is_file() else {}
            keys = ("output_token_throughput", "time_to_first_token", "inter_token_latency",
                    "request_latency", "request_count", "error_request_count", "cancelled_request_count",
                    "overall_usage_prompt_cache_read_pct", "context_overflow_count")
            cells.setdefault(cell.name, {})[arm] = dict(
                validation=receipt, metrics={key: data[key] for key in keys if key in data},
            )
    gains = {}
    for cell, arms in cells.items():
        rates = {
            arm: info["metrics"].get("output_token_throughput", {}).get("avg")
            for arm, info in arms.items() if info["validation"]["valid"]
        }
        orthrus_rate = rates.get("orthrus")
        if orthrus_rate:
            gains[cell] = {
                arm: 100 * (orthrus_rate / rate - 1)
                for arm, rate in rates.items() if arm != "orthrus" and rate
            }
    write_json(root / "summary.json", dict(
        deployments=deployments, trace=traces["ar"], cells=cells, orthrus_gain_pct=gains,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path)
    parser.add_argument("--summarize", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--deployment", type=Path)
    parser.add_argument("--aiperf")
    parser.add_argument("--url")
    parser.add_argument("--concurrency")
    parser.add_argument("--duration", type=int, default=900)
    args = parser.parse_args()
    if args.prepare:
        prepare_trace(args.prepare)
    elif args.summarize:
        summarize(args.summarize)
    else:
        run(args)


if __name__ == "__main__":
    main()
