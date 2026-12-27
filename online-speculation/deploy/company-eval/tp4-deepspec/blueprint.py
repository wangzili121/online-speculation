"""Run the pinned serving-blueprint AIPerf Chat profiles."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from urllib.request import urlopen

from prepare import write_json

REVISION = "65939dbfc4f864f52302090d8b4bbae0ef393a91" if os.getenv("CORE_PR28") == "1" else "d7bb51fb2843921db2b48702cfaa9ce08bfc1dfe"
ARMS = ("ar", "mtp3", "orthrus")
CONTEXT, MAX_ACTIVE, AGENTX_DURATION = 262144, 8, 1800
AGENTX_DATASET = "semianalysis_cc_traces_weka_062126_256k" if os.getenv("CORE_PR28") == "1" else "semianalysis_cc_traces_weka_062126"
AGENTX_DURATION = int(os.getenv("AGENTX_DURATION_SECONDS", str(AGENTX_DURATION)))
TOKENIZER = "co-agent-serving/Qwen3.8-27B"
CHAT = {
    "ignore_eos": True, "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": False},
    "stream_options": {"include_usage": True},
}
PROFILES = ("preflight", "initial-c1", "initial-c4", "low", "normal", "cold", "warm", "decode")
METRICS = (
    "request_count", "error_request_count", "cancelled_request_count",
    "total_usage_prompt_tokens", "total_usage_completion_tokens", "total_isl",
    "total_output_tokens", "total_usage_prompt_cache_read_tokens",
    "overall_usage_prompt_cache_read_pct", "time_to_first_token",
    "inter_token_latency", "request_latency", "input_token_throughput", "output_token_throughput",
)


def read_json(path):
    return json.loads(path.read_bytes())


def cells(concurrency, limit=MAX_ACTIVE):
    result = []

    def add(profile, label, isl, osl, active, requests, seed, prefix=0):
        cell = dict(profile=profile, label=label, isl=isl, osl=osl, concurrency=active,
                    requests=requests, seed=seed, prefix=prefix)
        if active > limit:
            cell["skip"] = f"C{active} exceeds the common TP4 active-request capacity of {limit}"
        elif prefix + isl + osl > CONTEXT:
            cell["skip"] = f"Prompt and output budget {prefix + isl + osl} exceeds {CONTEXT}"
        result.append(cell)

    add("preflight", "chat-sse", 128, 64, 1, 1, 20110001)
    for length in (128, 256, 512, 1024):
        add("initial-c1", f"initial-concurrency1-isl{length}", length, 64, 1, 4, 20110001)
    for length in (256, 512, 1024):
        add("initial-c4", f"initial-concurrency4-isl{length}", length, 128, 4, 8, 20110002)
    add("low", "low-isl8192-concurrency16", 8192, 1024, 16, 32, 20100003)
    add("normal", "normal-isl32768-concurrency32", 32768, 1024, 32, 64, 20100004)
    for active in concurrency:
        requests = active * 8
        for length, seed in ((131072, 20391779), (524288, 20391780)):
            add("cold", f"cold-prefill-{length}-c{active}", length, 1, active, requests, seed)
        for prefix, length, seed in ((65536, 1024, 20260707), (262144, 2048, 20260708)):
            add("warm", f"warm-prefix-{prefix + length}-c{active}", length, 256, active, requests, seed, prefix)
        for name, output, seed in (("short", 128, 20410001), ("long", 4096, 20420001)):
            for offset, length in enumerate((32768, 131072)):
                add("decode", f"decode-{name}-{length}-c{active}", length, output, active, requests, seed + offset)
    return result


def plan(args):
    matrix = list(map(int, args.concurrency.split(",")))
    limit = 32 if args.wave2 else MAX_ACTIVE
    service_slots = limit
    if args.wave2:
        from core_profile import blueprint_profile, profile
        if os.getenv("CORE_AGENTX_SERVER_SLOTS"):
            service_slots = blueprint_profile(matrix, CONTEXT, CONTEXT - 1, True, agentx_width=16)["slots"]
        else:
            profile("speed", matrix)
    if len(set(matrix)) != len(matrix) or any(c < 1 or c > limit for c in matrix):
        raise ValueError("Choose distinct AgentX session concurrency values in the supported range")
    contract = dict(
        blueprint_revision=REVISION, result_class="exploratory", goal="compare against same-card PyPTO MTP3" if os.getenv("CORE_PR28") == "1" else "compare against same-card vLLM-Ascend MTP3",
        acceptance_thresholds=None, pd_mode="pd-hybrid", tp=4, max_active=service_slots, max_context=CONTEXT,
        short_service_context=4096, long_orthrus_fused_vocab=bool(args.long_fused_vocab),
        endpoint="chat", streaming=True, prompt_corpus="coding",
        chat_extras=CHAT, request_timeout_seconds=3600, repeats=1,
        agentx_concurrency=matrix, agentx_dataset=AGENTX_DATASET,
        agentx_duration_seconds=AGENTX_DURATION, agentx_seed=20260707, diagnostic_request_multiplier=8,
        order=["preflight", "initial-c1", "initial-c4", "low", "normal", "agentx", "cold", "warm", "decode"],
        cells=cells(matrix, limit),
    )
    if os.getenv("CORE_PR28_AGENTX_DUAL_F616") == "1":
        contract["goal"] = "Orthrus-only fixed-tree replay or historical PR28 MTP3 comparison (4-7 baseline, 0-3 retake)"
    if args.out.exists() and read_json(args.out) != contract:
        raise ValueError("Blueprint contract differs. Choose a new result directory.")
    write_json(args.out, contract)


def command(args, contract, cell, directory):
    cmd = [
        args.aiperf, "profile", "--url", args.url, "--model", "qwen38-tp4",
        "--tokenizer", TOKENIZER, "--endpoint-type", "chat", "--streaming",
        "--prompt-corpus", contract["prompt_corpus"], "--isl", str(cell["isl"]), "--isl-stddev", "0",
        "--osl", str(cell["osl"]), "--num-prompts", str(cell["requests"]),
        "--request-count", str(cell["requests"]), "--concurrency", str(cell["concurrency"]),
        "--random-seed", str(cell["seed"]), "--extra-inputs", json.dumps(contract["chat_extras"]),
    ]
    if cell["prefix"]:
        cmd += ["--num-prefix-prompts", "1", "--prefix-prompt-length", str(cell["prefix"]),
                "--warmup-request-count", "1", "--num-warmup-sessions", "1"]
    return cmd + ["--artifact-dir", str(directory), "--request-timeout-seconds",
                  str(contract["request_timeout_seconds"]), "--wait-for-model-timeout", "0",
                  "--no-server-metrics", "--no-gpu-telemetry", "--export-level", "records",
                  "--record-processors", "1"]


def snapshot(url, path):
    with urlopen(url + "/metrics", timeout=15) as response:
        path.write_bytes(response.read())


def run(args, contract, selected, *, cold_start_only=False):
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "deployment.json", read_json(args.deployment))
    failed = []
    for cell in selected:
        if "skip" in cell:
            continue
        root = args.out / cell["label"]
        root.mkdir()
        cmd = command(args, contract, cell, root / "aiperf")
        write_json(root / "command.json", cmd)
        snapshot(args.url, root / "metrics-before.txt")
        if cell["profile"] == "cold" and cold_start_only:
            before = read_json(root / "metrics-before.txt")["tp4"]["cache"]
            if before["prefix_cache_hits_tokens"] != 0:
                raise RuntimeError("Cold cache hits before measurement")
        with (root / "client.log").open("w") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
        snapshot(args.url, root / "metrics-after.txt")
        profile = root / "aiperf/profile_export_aiperf.json"
        data = read_json(profile) if profile.is_file() else {}
        metrics = {key: data[key] for key in METRICS if key in data}
        completed = metrics.get("request_count", {}).get("avg")
        output = metrics.get("total_usage_completion_tokens", {}).get("avg")
        inputs = metrics.get("total_usage_prompt_tokens", {}).get("avg")
        cache_read = metrics.get("total_usage_prompt_cache_read_tokens", {}).get("avg")
        errors = data.get("error_summary")
        passed = (result.returncode == 0 and completed == cell["requests"] and errors == []
                  and not data.get("was_cancelled") and isinstance(inputs, (float, int)) and inputs > 0
                  and isinstance(output, (float, int)) and 0 < output <= completed * cell["osl"])
        if cell["prefix"]:
            passed = passed and isinstance(cache_read, (float, int)) and cache_read > 0
        if cell["profile"] == "cold" and not cold_start_only:
            passed = passed and cache_read in (None, 0)
        write_json(root / "validation.json", dict(passed=passed, returncode=result.returncode,
                                                 metrics=metrics, errors=errors,
                                                 uncached_prompt_tokens=inputs - cache_read
                                                 if inputs is not None and cache_read is not None else None))
        print(f"{cell['label']} completed {completed}/{cell['requests']} valid={passed}", flush=True)
        if not passed:
            failed.append(cell["label"])
    if failed:
        raise SystemExit(f"Invalid AIPerf cells: {', '.join(failed)}")


def summarize(args, contract, selected):
    deployments = {arm: read_json(args.out / arm / "deployment.json") for arm in ARMS}
    common = ("host", "physical_cards", "tp", "dp", "pd_mode", "model_index_sha256",
              "tokenizer_sha256", "model_context", "max_active", "prefix_cache")
    if any(info[key] != deployments["ar"][key] for info in deployments.values() for key in common):
        raise ValueError("Blueprint deployments do not share the same model and resources")
    results = []
    for cell in selected:
        if "skip" in cell:
            results.append(dict(cell, status="skipped"))
            continue
        arms = {}
        for arm in ARMS:
            path = args.out / arm / cell["label"] / "validation.json"
            arms[arm] = read_json(path) if path.is_file() else dict(passed=False)
        valid = all(result["passed"] for result in arms.values())
        result = dict(cell, status="measured" if valid else "invalid", arms=arms)
        if valid:
            rates = {arm: arm_result["metrics"].get("output_token_throughput", {}).get("avg")
                     for arm, arm_result in arms.items()}
            if rates["orthrus"]:
                result["orthrus_gain_pct"] = {arm: 100 * (rates["orthrus"] / rates[arm] - 1)
                                              for arm in ("ar", "mtp3") if rates[arm]}
        results.append(result)
    write_json(args.out / "summary.json", dict(
        blueprint_revision=REVISION, result_class=contract["result_class"], deployments=deployments, cells=results,
    ))
    if any(cell["status"] == "invalid" for cell in results):
        raise SystemExit("Blueprint stage contains invalid cells")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "summarize"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--wave2", action="store_true")
    parser.add_argument("--concurrency", default="1,4,8")
    parser.add_argument("--long-fused-vocab", type=int, choices=(0, 1), default=0)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--deployment", type=Path)
    parser.add_argument("--aiperf")
    parser.add_argument("--url")
    args = parser.parse_args()
    if args.action == "plan":
        plan(args)
        return
    if args.plan is None or args.profile is None:
        parser.error("--plan and --profile are required")
    contract = read_json(args.plan)
    if contract["blueprint_revision"] != REVISION:
        raise ValueError("Blueprint contract revision differs from the runner")
    selected = [cell for cell in contract["cells"] if cell["profile"] == args.profile]
    if not selected:
        raise ValueError("Selected Blueprint profile is absent")
    if args.action == "run":
        if args.deployment is None or not args.aiperf or not args.url:
            parser.error("--deployment, --aiperf and --url are required")
        run(args, contract, selected)
    else:
        summarize(args, contract, selected)


if __name__ == "__main__":
    main()
