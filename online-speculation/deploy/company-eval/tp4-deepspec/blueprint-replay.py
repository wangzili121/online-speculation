"""Replay an integer token fixture with AIPerf and OpenAI SSE metrics."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
from urllib.request import Request, urlopen


def write_validation(root, receipt):
    (root / "validation.json").write_text(json.dumps(receipt, indent=2) + "\n")


def snapshot_metrics(args, root, boundary):
    if args.metrics_path is None:
        return
    key = os.environ.get("BLUEPRINT_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    request = Request(args.url.rstrip("/") + args.metrics_path, headers=headers)
    with urlopen(request, timeout=15) as response:
        (root / f"metrics-{boundary}.txt").write_bytes(response.read())


def run_cell(root, item, fixture, directory, log_name):
    with (root / log_name).open("w") as log:
        run = subprocess.run(item["command"], stdout=log, stderr=subprocess.STDOUT, check=False)
    profile = root / directory / "profile_export_aiperf.json"
    metrics = json.loads(profile.read_bytes()) if profile.is_file() else {}
    completed = metrics.get("request_count", {}).get("avg")
    output = metrics.get("total_output_tokens", {}).get("avg")
    input_tokens = metrics.get("total_isl", {}).get("avg")
    errors = metrics.get("error_summary")
    passed = (run.returncode == 0 and completed == item["requests"] and errors == []
              and input_tokens == item["input_tokens"]
              and not metrics.get("was_cancelled", False)
              and type(output) in (int, float) and 0 < output <= item["requests"] * item["output"]
              and (not fixture["ignore_eos"] or output == item["requests"] * item["output"]))
    cache_read = metrics.get("total_usage_prompt_cache_read_tokens", {}).get("avg")
    prefix = item.get("prefix_tokens")
    # A backend may reuse one less cache block at a recurrent-state boundary.
    # The measured group still needs to have used the seeded long prefix.
    if prefix is not None:
        passed = passed and isinstance(cache_read, (int, float)) and (
            cache_read >= item["requests"] * (prefix - 256)
        )
    receipt = dict(passed=passed, returncode=run.returncode, completed=completed,
                   cache_read_tokens=cache_read, seeded_prefix_tokens=prefix,
                   input_tokens=input_tokens, output_tokens=output, errors=errors)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--cell", action="append")
    parser.add_argument("--aiperf", default="aiperf")
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    tokenizer = parser.add_mutually_exclusive_group(required=True)
    tokenizer.add_argument("--tokenizer", type=Path, help="Local tokenizer directory")
    tokenizer.add_argument("--tokenizer-repo-id", help="Tokenizer ID in the local Hugging Face cache")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--deployment-record", type=Path,
                        help="Snapshot of the service identity and physical resources")
    parser.add_argument("--ttft-slo-ms", type=float)
    parser.add_argument("--tpot-slo-ms", type=float)
    parser.add_argument("--warmup-wave", action="store_true",
                        help="Replay one wave per cell before starting a separate timed run")
    parser.add_argument("--metrics-path", help="Snapshot a service metrics path before and after timing")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.metrics_path is not None and not args.metrics_path.startswith("/"):
        parser.error("--metrics-path must be an absolute endpoint path")
    if args.tokenizer is not None:
        tokenizer_name = str(args.tokenizer.resolve())
    else:
        tokenizer_name = args.tokenizer_repo_id
        if not re.fullmatch(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", tokenizer_name):
            parser.error("--tokenizer-repo-id requires a namespace/name ID")
    slo = {
        "time_to_first_token": args.ttft_slo_ms,
        "inter_token_latency": args.tpot_slo_ms,
    }
    if any(value is not None for value in slo.values()):
        if not all(value is not None and math.isfinite(value) and value > 0 for value in slo.values()):
            parser.error("Specify positive, finite values for both --ttft-slo-ms and --tpot-slo-ms")
    else:
        slo.clear()

    source = args.fixture.read_bytes()
    fixture = json.loads(source)
    identity = args.deployment_record.read_bytes() if args.deployment_record else None
    if identity is not None and not isinstance(json.loads(identity), dict):
        parser.error("Deployment record must be a JSON object")
    args.out.mkdir(parents=True, exist_ok=False)
    if identity is not None:
        (args.out / "deployment.json").write_bytes(identity)
    cells = fixture["cells"]
    fixture_labels = [cell["label"] for cell in cells]
    if not fixture_labels or len(set(fixture_labels)) != len(fixture_labels):
        parser.error("The fixture must have unique cell labels")
    if args.cell:
        selected = set(args.cell)
        missing = selected - set(fixture_labels)
        if missing:
            parser.error(f"unknown cells: {sorted(missing)}")
        cells = [cell for cell in cells if cell["label"] in selected]

    plan = {}
    for cell in cells:
        label = cell["label"]
        concurrency = cell["concurrency"]
        output = cell.get("output", fixture["output"])
        if not label or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in label):
            raise ValueError(f"invalid cell label {label!r}")
        if not 1 <= concurrency <= len(cell["prompts"]):
            raise ValueError(f"invalid concurrency for {label}")
        rows = []
        request_ids = cell.get("request_ids", list(map(str, range(len(cell["prompts"])))))
        if (len(request_ids) != len(cell["prompts"])
                or any(not isinstance(value, str) or not value for value in request_ids)
                or len(set(request_ids)) != len(request_ids)):
            raise ValueError(f"invalid request IDs in {label}")
        for request_id, prompt in zip(request_ids, cell["prompts"], strict=True):
            if not prompt or any(type(token) is not int or token < 0 for token in prompt):
                raise ValueError(f"{label} requires nonnegative integer token IDs")
            if len(prompt) + output > fixture["context"]:
                raise ValueError(f"request {request_id} exceeds the context in {label}")
            payload = dict(model=args.model, prompt=prompt, max_tokens=output,
                           temperature=fixture["temperature"], ignore_eos=fixture["ignore_eos"],
                           stream=True, stream_options={"include_usage": True})
            rows.append(dict(session_id=request_id, payloads=[payload]))
        root = args.out / label
        root.mkdir()
        inputs = (root / "inputs.json").resolve()
        inputs.write_text(json.dumps({"data": rows}) + "\n")
        command = [
            args.aiperf, "profile", "--url", args.url, "--model", args.model,
            "--tokenizer", tokenizer_name, "--endpoint-type", "completions",
            "--streaming", "--use-server-token-count", "--custom-dataset-type", "inputs-json",
            "--input-file", str(inputs), "--dataset-sampling-strategy", "sequential",
            "--concurrency", str(concurrency), "--request-count", str(len(rows)),
            "--no-server-metrics", "--no-gpu-telemetry", "--export-level", "records",
            "--record-processors", "1", "--request-timeout-seconds", "3600",
            "--wait-for-model-timeout", "0",
            "--random-seed", "20261211", "--artifact-dir", str((root / "aiperf").resolve()),
        ]
        plan[label] = dict(command=command, requests=len(rows), concurrency=concurrency,
                           output=output, input_tokens=sum(map(len, cell["prompts"])),
                           payload_sha256=sha256(inputs.read_bytes()).hexdigest())
        prefix = cell.get("prefix_tokens")
        if prefix is not None:
            seed = cell.get("warmup_prompt")
            if not args.warmup_wave or len(seed) != prefix or any(row[:prefix] != seed for row in cell["prompts"]):
                raise ValueError(f"Invalid shared prefix or missing warmup in {label}")
            plan[label]["prefix_tokens"] = prefix
        if args.warmup_wave:
            warmup_rows = rows[:concurrency]
            warmup_output = output
            if prefix is not None:
                warmup_rows = [dict(session_id="seed", payloads=[
                    dict(rows[0]["payloads"][0], prompt=seed, max_tokens=1)
                ])]
                warmup_output = 1
            warmup_inputs = root / "warmup-inputs.json"
            warmup_inputs.write_text(json.dumps({"data": warmup_rows}) + "\n")
            warmup_command = command.copy()
            warmup_command[warmup_command.index("--input-file") + 1] = str(warmup_inputs.resolve())
            warmup_command[warmup_command.index("--request-count") + 1] = str(len(warmup_rows))
            warmup_command[warmup_command.index("--concurrency") + 1] = str(len(warmup_rows))
            warmup_command[-1] = str((root / "warmup").resolve())
            plan[label]["warmup"] = dict(
                command=warmup_command, requests=len(warmup_rows), output=warmup_output,
                input_tokens=sum(len(row["payloads"][0]["prompt"]) for row in warmup_rows),
                payload_sha256=sha256(warmup_inputs.read_bytes()).hexdigest(),
            )
    (args.out / "plan.json").write_text(json.dumps(dict(fixture_sha256=sha256(source).hexdigest(),
                                                       fixture_cells=fixture_labels,
                                                       deployment_sha256=sha256(identity).hexdigest() if identity else None,
                                                       slo_ms=slo, warmup_wave=args.warmup_wave, cells=plan), indent=2) + "\n")
    if args.execute:
        failures = []
        for label, item in plan.items():
            root = args.out / label
            warmup = item.get("warmup")
            if warmup is not None:
                warmup_receipt = run_cell(root, warmup, fixture, "warmup", "warmup.log")
                if not warmup_receipt["passed"]:
                    write_validation(root, dict(passed=False, warmup=warmup_receipt))
                    failures.append(label)
                    continue
            snapshot_metrics(args, root, "before")
            receipt = run_cell(root, item, fixture, "aiperf", "client.log")
            if warmup is not None:
                receipt["warmup"] = warmup_receipt
            write_validation(root, receipt)
            snapshot_metrics(args, root, "after")
            if not receipt["passed"]:
                failures.append(label)
        if failures:
            parser.exit(1, f"AIPerf cells failed: {', '.join(failures)}\n")


if __name__ == "__main__":
    main()
