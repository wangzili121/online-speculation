"""Run the pinned AgentX scenario and summarize the three TP4 services."""

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path
from importlib import import_module
import subprocess
import tempfile
from urllib.request import urlopen

from blueprint import AGENTX_DATASET, AGENTX_DURATION, ARMS, CHAT, TOKENIZER, read_json
from prepare import write_json
import native_mtp
import agentx_capture

DATASET_REPO = "semianalysisai/cc-traces-weka-062126-256k" if os.getenv("CORE_PR28") == "1" else "semianalysisai/cc-traces-weka-062126"
DATASET_REVISION = "8fecd2fc56694469f758f0afbbb6335ad3043740" if os.getenv("CORE_PR28") == "1" else "23f152f6f0f9399a85901b89a6458def0ef16729"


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
    deployment = read_json(args.deployment)
    for name, path in (("deployment.json", args.deployment), ("trace.json", args.trace)):
        dest = args.out / name
        payload = read_json(path)
        if dest.exists() and read_json(dest) != payload:
            raise ValueError(f"AgentX resume settings differ: {dest}")
        write_json(dest, payload)
    failed = []
    concurrency_values = tuple(map(int, args.concurrency.split(",")))
    if os.getenv("NIGHT_C64") == "1":
        if concurrency_values != (64,) or os.getenv("AGENTX_FIXED32") == "1":
            raise ValueError("C64 requires duration replay")
    elif len(set(concurrency_values)) != len(concurrency_values) or any(c not in range(1, 9) and c not in (16, 32) for c in concurrency_values):
        raise ValueError("AgentX client concurrency must be distinct and within 1–8, 16 or 32")
    for concurrency in concurrency_values:
        cell = args.out / f"c{concurrency}"
        if cell.exists():
            receipt = cell / "validation.json"
            if receipt.is_file() and read_json(receipt).get("valid"):
                print(f"Resume AgentX C{concurrency}: {cell}", flush=True)
                continue
            cell.rename(args.out / f"incomplete-c{concurrency}-{time.time_ns()}")
        cell.mkdir(exist_ok=False)
        command = [
            args.aiperf, "profile", "--scenario", "inferencex-agentx-mvp",
            "--url", args.url, "--model", "qwen38-tp4",
            "--tokenizer", TOKENIZER, "--endpoint-type", "chat",
            "--public-dataset", AGENTX_DATASET, "--concurrency", str(concurrency),
            "--max-context-length", "262144", "--random-seed", "20260707",
            "--use-server-token-count", "--streaming",
            "--extra-inputs", json.dumps(CHAT),
            "--cache-bust", "first_turn_prefix", "--benchmark-duration", str(AGENTX_DURATION),
            "--request-timeout-seconds", "7200" if concurrency == 64 else "3600", "--wait-for-model-timeout", "0",
            "--no-gpu-telemetry", "--no-server-metrics", "--export-level", "records",
            "--record-processors", "1", "--artifact-dir", str(cell / "aiperf"),
        ]
        fixed32 = os.getenv("AGENTX_FIXED32") == "1"
        if fixed32:
            if concurrency != 32:
                raise ValueError("Fixed-tree replay requires C32")
            command += ["--unsafe-override", "--dataset-sampling-strategy", "sequential",
                        "--trajectory-start-min-ratio", "0", "--trajectory-start-max-ratio", "0"]
        write_json(cell / "command.json", command)
        light = os.getenv("AGENTX_LIGHT_CAPTURE") == "1"
        if fixed32 and not light:
            raise ValueError("Fixed-tree replay requires the cold-start capture overlay")
        if light:
            initial = agentx_capture.metrics(args.url)
        else:
            snapshot_metrics(args.url, cell, "before")
            initial = read_json(cell / "metrics-before.txt") if native_mtp.enabled() else {}
        if (os.getenv("CORE_PR28") == "1" and deployment["arm"] == "mtp3"
                and deployment["max_active"] == 32):
            check_full_mtp3(initial)
        if os.getenv("CORE_PR28_AGENTX_FIXED") == "1" and deployment["arm"] == "orthrus":
            graph = deployment["orthrus_config"]
            if os.getenv("CORE_ULTIMATE") == "1":
                schedule_arm = os.getenv("AGENTX_SCHED_ARM")
                check_ultimate_agentx(initial, deployment, schedule_arm=schedule_arm)
                if os.getenv("AGENTX_SEALED") == "1":
                    print("Verified schedule", deployment["server_launch"]["environment"].get("TP4_ORTHRUS_SCHEDULE_MODE", "mtp_parity"),
                          "quota", initial["scheduler"]["decode_quota_min"],
                          "overtakes", initial["scheduler"].get("max_admission_overtakes"), flush=True)
                elif schedule_arm:
                    print(f"Orthrus scheduler verified: {schedule_arm} {initial['scheduler']['admission_policy']}", flush=True)
                print("Ultimate AgentX runtime verified: 1,835,008 live KV, 1G/4G rings, sharded embedding, dynamic widths, device prefix states, host copies disabled", flush=True)
            else:
                if not graph.get("compact_heap") or graph.get("reserve_prefill") is not False:
                    raise ValueError("Orthrus compact heap or prefill reservation differs from contract")
                check_compact_ring(initial)
                print("Orthrus runtime verified: 1G/4G ring heaps, W16 closed loop, Mean64", flush=True)
        probe = os.getenv("AGENTX_PROBE") == "1"
        if probe:
            command.append("--unsafe-override")
            write_json(cell / "command.json", command)
        if light:
            with tempfile.TemporaryDirectory(prefix=".client-capture-", dir=cell) as temp:
                agentx_capture.prepare_overlay(Path(temp), fixed32=fixed32)
                env = dict(os.environ, PYTHONPATH=temp, AGENTX_CAPTURE_DIR=str(cell),
                           AGENTX_CAPTURE_URL=args.url)
                if fixed32:
                    env['AGENTX_FIXED32_LIVE'] = '1'
                expected = args.out.parent / "expected-fixed-trees.json"
                if fixed32 and expected.is_file():
                    env["AGENTX_FIXED32_EXPECTED"] = str(expected)
                with (cell / "client.log").open("w") as log:
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
                    try:
                        returncode = process.wait()
                    finally:
                        if process.poll() is None:
                            process.terminate()
                            process.wait(timeout=30)
            if not all((cell / f"metrics-{boundary}.txt").is_file() for boundary in ("before", "after")):
                raise RuntimeError(f"Formal AgentX phase snapshots missing: {cell}")
        else:
            with (cell / "client.log").open("w") as log, (cell / "runtime-samples.jsonl").open("w") as samples:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                try:
                    while process.poll() is None:
                        try:
                            with urlopen(args.url + "/metrics", timeout=5) as response:
                                sample = json.loads(response.read())
                            samples.write(json.dumps({"time": time.time(), "scheduler": sample.get("scheduler"),
                                                      "memory": sample.get("tp4", {}).get("memory"),
                                                      "cache": sample.get("tp4", {}).get("cache"),
                                                      "max_decode_batch_size": sample.get("tp4", {}).get("max_decode_batch_size")}) + "\n")
                            samples.flush()
                        except (OSError, ValueError):
                            pass
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            pass
                finally:
                    if process.poll() is None:
                        process.terminate()
                        process.wait(timeout=30)
                returncode = process.returncode
            snapshot_metrics(args.url, cell, "after")
        profile = cell / "aiperf/profile_export_aiperf.json"
        data = read_json(profile) if profile.is_file() else {}
        if light:
            drains = cell / "tree-drains.jsonl"
            data["agentx_tree_drains"] = [json.loads(line) for line in drains.read_text().splitlines()] if drains.is_file() else []
            if profile.is_file():
                write_json(profile, data)
            if drains.is_file():
                drains.unlink()
        metadata = data.get("metadata", {})
        completed = data.get("request_count", {}).get("avg") or 0
        valid = (returncode == 0 and completed > 0 and not data.get("was_cancelled")
                 and metadata.get("submission_valid") is True)
        fixed_validation = None
        if fixed32:
            fixed_validation, _ = import_module("agentx-fixed32").check(cell, data)
            # AIPerf can reject coverage of the deliberately long stop guard
            # after a custom replay drains; never reinterpret request failures.
            coverage_only = False
            if returncode == 1:
                with (cell/'client.log').open(errors='replace') as stream:
                    coverage_only = any('ProfileMetricCoverageError' in line for line in stream)
            fixed_validation['coverage_exit'] = coverage_only
            fixed_validation["warmup_phase_disabled"] = True
            valid = fixed_validation["complete"] and (returncode == 0 or coverage_only)
            write_json(cell / "fixed-validation.json", fixed_validation)
        peak = []
        samples_path = cell / "runtime-samples.jsonl"
        for line in samples_path.read_text().splitlines() if samples_path.is_file() else ():
            sample = json.loads(line)
            peak.extend(v / 1024 for v in sample.get("hbm_mib", {}).values() if isinstance(v, (float, int)))
            for rank in sample.get("memory") or []:
                v = rank.get("sampled_peak_hbm_bytes") or rank.get("used_hbm_bytes")
                if isinstance(v, (int, float)) and v > 0:
                    peak.append(v / 2**30)
        host_prefix_mirror_zero = None
        if os.getenv("CORE_ULTIMATE") == "1" and deployment["arm"] == "orthrus":
            boundaries = [read_json(cell / f"metrics-{b}.txt") for b in ("before", "after")]
            host_prefix_mirror_zero = all(ultimate_host_mirror_disabled(x) for x in boundaries)
            valid = valid and host_prefix_mirror_zero
        error_count = data.get("error_request_count", {}).get("avg") or 0
        # A short unsafe-override profile remains exploratory, even if it completes.
        probe_pass = bool(probe and data and completed > 0 and error_count == 0 and peak
                          and max(peak) < 63 and returncode == 0 and not data.get("was_cancelled"))
        write_json(cell / "validation.json", dict(
            valid=valid, probe_pass=probe_pass, peak_hbm_gib=max(peak) if peak else None, returncode=returncode,
            completed=completed, submission_valid=metadata.get("submission_valid"),
            invalid_reasons=metadata.get("submission_invalid_reasons"), errors=data.get("error_summary"),
            fixed_tree_replay=fixed32, fixed_validation=fixed_validation,
            host_prefix_mirror_zero=host_prefix_mirror_zero,
        ))
        if light and valid:
            # AIPerf records export already contains source and tree identities.
            records = cell / "aiperf/profile_export.jsonl"
            if records.is_file():
                with records.open() as stream:
                    metadata_rows = [json.loads(line).get("metadata", {}) for line in stream]
                profiling = [m for m in metadata_rows if "profil" in str(m.get("phase_kind") or m.get("benchmark_phase") or "").lower()]
                if profiling and all(m.get("source_trace_id") and m.get("root_correlation_id") for m in profiling):
                    (cell / "aiperf/inputs.json").unlink(missing_ok=True)
                # All primary measurements and the resolved client config are in JSON/JSONL.
                for filename in ("profile_export_aiperf.csv", "profile_export_console.txt", "outputs.json"):
                    (cell / "aiperf" / filename).unlink(missing_ok=True)
                logs = cell / "aiperf/logs"
                if logs.is_dir() and not logs.is_symlink():
                    shutil.rmtree(logs)
                (cell / "client.log").unlink(missing_ok=True)
        print(f"AgentX C{concurrency}: completed={completed}, valid={valid}", flush=True)
        if not valid and not probe_pass:
            failed.append(concurrency)
    if failed:
        raise SystemExit(f"Invalid AgentX cells: {failed}")


def ultimate_host_mirror_disabled(snapshot):
    tp = snapshot.get("tp4", {})
    spec, cache = tp.get("speculative", {}), tp.get("cache", {})
    return (spec.get("host_prefix_mirror_active") is False and spec.get("effective_prefix_entries") in ((32,48,64) if os.getenv("AGENTX_DIAG") == "1" else (32,))
            and cache.get("host_snapshot_spills") == 0 and cache.get("host_snapshot_restores") == 0)


def check_ultimate_agentx(snapshot, deployment, *, schedule_arm=None):
    """Check the actual initialized engine before the client opens its timing window."""
    graph = deployment["orthrus_config"]
    expected_graph = dict(block_size=16, verify_max_candidates=15, dual_view=False,
                          compact_heap=True, sharded_embedding=True, reserve_prefill=False,
                          dynamic_block=True, entropy_wave_packing=True, dynamic_widths=[4,8,16],
                          draft_window_tokens=8192, draft_window_policy="mean")
    expected_config = dict(tp=4, dp=1, ep=1, devices=[0,1,2,3], max_num_seqs=32,
                           max_model_len=262144, max_num_batched_tokens=4096, kv_page_tokens=128,
                           kv_pool_tokens=1835008, kv_admission_budget_tokens=1835008,
                           mtp_draft_count=0, prefix_cache=True, prefix_cache_entries=64)
    cards = [4,5,6,7] if schedule_arm == "fifo" else [0,1,2,3]
    if (deployment.get("physical_cards") != cards or
            deployment.get("pypto_kv_admission_tokens") != 1835008 or
            any(graph.get(k) != v for k,v in expected_graph.items()) or
            any(snapshot["config"].get(k) != v for k,v in expected_config.items())):
        raise ValueError("Ultimate AgentX effective configuration differs from contract")
    env = deployment["server_launch"]["environment"]
    expected_env = dict(TP4_ORTHRUS_COMPACT_HEAP="1", TP4_ORTHRUS_SHARDED_EMBEDDING="1",
                        ORTHRUS_DYNAMIC_BLOCK="1", ORTHRUS_ENTROPY_WAVE_PACKING="1",
                        TP4_ORTHRUS_RESERVE_PREFILL="0", TP4_PAGED_HISTORY_NZ="1", TP4_ORTHRUS_HOST_PREFIX_MIRROR="0")
    if any(env.get(k) != v for k,v in expected_env.items()) or env.get("TP4_HOST_PROFILE") == "1":
        raise ValueError("Ultimate AgentX launch environment differs from contract")
    if os.getenv("AGENTX_SEALED") == "1":
        compare = os.getenv("AGENTX_FIFO_COMPARE") == "1"
        if compare:
            mode = {"bounded": None, "fifo": "strict_fifo"}[schedule_arm]
            limit = {"bounded": 2, "fifo": 0}[schedule_arm]
            if (env.get("TP4_ORTHRUS_SCHEDULE_MODE") != mode or
                    snapshot["scheduler"].get("max_admission_overtakes") != limit):
                raise ValueError("Unexpected scheduler mode or overtake limit")
        quota = 0.4 if compare else {"bounded": 0.4, "fifo": 0.0}[schedule_arm]
        if (snapshot["scheduler"].get("decode_quota_min") != quota
                or (not compare and env.get("TP4_ORTHRUS_SCHEDULE_MODE", "mtp_parity") != "mtp_parity")
                or env.get("TP4_ORTHRUS_DECODE_QUOTA_MIN") != (None if quota else "0")
                or snapshot["tp4"]["speculative"].get("effective_prefix_entries") != 64):
            raise ValueError("Expected mtp_parity, verified quota and 64 device mirrors")
    elif schedule_arm:
        overtake = {"bounded": 2, "fifo": 0}[schedule_arm]
        expected = dict(adaptive_short_lane=True, max_overtakes=overtake, hard_wait_ns=30_000_000_000)
        default = os.getenv("AGENTX_DIAG") == "1"
        if (snapshot["scheduler"].get("admission_policy") != expected
                or env.get("TP4_ORTHRUS_MAX_OVERTAKES", "2" if default else None) != str(overtake)
                or env.get("TP4_ORTHRUS_HARD_WAIT_S", "30" if default else None) != "30"):
            raise ValueError(f"Unexpected {schedule_arm} scheduler configuration")
    tp = snapshot["tp4"]
    cache = tp["cache"]
    physical_pages = cache["free_blocks"] + cache["used_blocks"] + 1
    live = min(cache["admission_budget_pages"], physical_pages - 1 - cache["admission_watermark_pages"]) * 128
    if (tp["state_slots"] != 32 or live != 1835008 or physical_pages != graph["pool_pages"] or
            any(rank.get("target_kv_pool_bytes") != graph["kv_bytes_per_rank"] for rank in tp["memory"])):
        raise ValueError(f"Ultimate AgentX actual KV capacity differs: {live} live tokens")
    check_compact_ring(snapshot)
    if not ultimate_host_mirror_disabled(snapshot):
        raise ValueError("Host mirrors must be disabled with verified resident prefix states")
    spec = tp["speculative"]
    # A BF16 full-vocabulary embedding is split along hidden width across four ranks.
    expected_shard_bytes = 248320 * 1280 * 2
    if (spec.get("dynamic_width", {}).get("widths") != [4,8,16] or
            spec.get("entropy_wave_packing") is not True or spec.get("sharded_embedding") is not True or
            spec.get("embedding_shard_bytes") != [expected_shard_bytes]*4):
        raise ValueError("Ultimate AgentX dynamic widths / actual sharded embedding not initialized")


def check_full_mtp3(snapshot):
    native_mtp.counters(snapshot)
    scheduler = snapshot["scheduler"]
    if not {"fit_admissions", "guarded_decodes", "split_batches", "reduced_chunks"} <= scheduler.keys():
        raise ValueError("PR28 scheduler optimizations are not active")
    check_compact_ring(snapshot)
    print("PR28 AgentX runtime verified: paged rounds, scheduler fast paths, 1G/4G ring heaps", flush=True)


def check_compact_ring(snapshot):
    memory = snapshot["tp4"]["memory"]
    expected_ring = [0, 0, 1 << 30, 4 << 30]
    if len(memory) != 4 or any(rank.get("ring_heap_bytes") != expected_ring for rank in memory):
        raise ValueError("Compact 1G/4G ring heap not verified on four ranks")


def mtp_counter(cell, metric):
    try:
        values = []
        for boundary in ("before", "after"):
            raw = (cell / f"metrics-{boundary}.txt").read_text()
            matches = re.findall(rf"^{re.escape(metric)}(?:_total)?(?:\{{[^\n]*\}})?\s+(\S+)", raw, re.M)
            if not matches:
                return None
            values.append(sum(int(float(v)) for v in matches))
        return values[1] - values[0]
    except (OSError, ValueError):
        return None


def acceptance(cell, arm="orthrus"):
    if arm == "mtp3" and native_mtp.enabled():
        try:
            before, after = (native_mtp.counters(read_json(cell / f"metrics-{boundary}.txt"))
                             for boundary in ("before", "after"))
            rounds, accepted = after["rounds"] - before["rounds"], after["accepted"] - before["accepted"]
            if rounds <= 0 or accepted < 0:
                return None
            proposed = after["proposed"] - before["proposed"]
            return dict(rounds=rounds, accepted=accepted, proposed=proposed,
                        accepted_per_request_round=accepted / rounds)
        except (OSError, KeyError, ValueError, TypeError):
            return None
    if arm == "mtp3":
        rounds = mtp_counter(cell, "vllm:spec_decode_num_drafts")
        accepted = mtp_counter(cell, "vllm:spec_decode_num_accepted_tokens")
        if not rounds or rounds < 0 or accepted is None or accepted < 0:
            return None
        return dict(rounds=rounds, accepted=accepted, accepted_per_request_round=accepted / rounds)

    try:
        before, after = (
            read_json(cell / f"metrics-{boundary}.txt")["tp4"]["speculative"]
            for boundary in ("before", "after")
        )
        rounds = after["rounds"] - before["rounds"]
        accepted = after["accepted"] - before["accepted"]
        proposed = after.get("proposed", 0) - before.get("proposed", 0)
    except (OSError, KeyError, TypeError, ValueError):
        return None
    if rounds <= 0 or accepted < 0:
        return None
    return dict(rounds=rounds, accepted=accepted, proposed=proposed,
                accepted_per_request_round=accepted / rounds)


def tpot_metrics(cell):
    # AIPerf's record export exposes actual per-request decode duration.
    path = cell / "aiperf/profile_export.jsonl"
    if not path.is_file():
        return None
    values = []
    with path.open() as stream:
        for line in stream:
            record = json.loads(line).get("metrics", {})
            duration = record.get("decode_duration", {}).get("value")
            tokens = record.get("output_sequence_length", {}).get("value")
            if isinstance(duration, (float, int)) and isinstance(tokens, int) and tokens > 1:
                values.append(duration / (tokens - 1))
    if not values:
        return None
    values.sort()
    def percentile(q):
        pos = (len(values) - 1) * q
        low = int(pos)
        return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (pos - low)
    return {"avg": sum(values) / len(values), "p50": percentile(.5), "p95": percentile(.95), "unit": "ms"}


def runtime_samples(cell):
    path = cell / "runtime-samples.jsonl"
    if not path.is_file():
        return {}
    samples = [json.loads(line) for line in path.read_text().splitlines()]
    active = [s.get("active", (s.get("scheduler") or {}).get("active")) for s in samples]
    active = [v for v in active if isinstance(v, int)]
    queued = [s.get("queued", (s.get("scheduler") or {}).get("queued")) for s in samples]
    queued = [v for v in queued if isinstance(v, int)]
    decodes = [s["max_decode_batch_size"] for s in samples if isinstance(s.get("max_decode_batch_size"), int)]
    # Reconstruct the overlap of completed requests' decode intervals from AIPerf records.
    # This is a lower bound on simultaneous decoding when requests are cancelled.
    events = []
    records = cell / "aiperf/profile_export.jsonl"
    if records.is_file():
        with records.open() as stream:
            for line in stream:
                record = json.loads(line)
                meta = record.get("metadata", record)
                metrics = record.get("metrics", {})
                start = meta.get("request_start_ns")
                end = meta.get("request_end_ns")
                ttft = metrics.get("time_to_first_token", {}).get("value")
                if all(isinstance(v, (float, int)) for v in (start, end, ttft)):
                    first = start + int(ttft * 1_000_000)
                    if first < end:
                        events.extend(((first, 1), (end, -1)))
    current = peak = 0
    for _, change in sorted(events):
        current += change
        peak = max(peak, current)
    return dict(active_mean=sum(active)/len(active) if active else None,
                active_peak=max(active, default=None), queued_peak=max(queued, default=None),
                max_decode_batch_size=max(decodes, default=None),
                completed_decode_overlap_peak=peak if events else None)


def summarize(root, *, allow_slot_difference=False, historical_cross_quartet=False, orth_only=False):
    selected = tuple(arm for arm in ARMS if (root / arm).is_dir())
    if orth_only:
        if selected != ("orthrus",) or allow_slot_difference or historical_cross_quartet:
            raise ValueError("Expected an Orthrus-only AgentX result")
    elif "mtp3" not in selected:
        raise ValueError("AgentX summary requires a measured MTP3 baseline")
    reference = "orthrus" if orth_only else "mtp3"
    deployments = {arm: read_json(root / arm / "deployment.json") for arm in selected}
    fields = ("host", "physical_cards", "tp", "dp", "pd_mode", "model_index_sha256",
              "tokenizer_sha256", "model_context", "max_active", "prefix_cache")
    if historical_cross_quartet:
        if (set(selected) != {"mtp3", "orthrus"} or allow_slot_difference or
                deployments["mtp3"]["physical_cards"] != [4, 5, 6, 7] or
                deployments["orthrus"]["physical_cards"] != [0, 1, 2, 3] or
                any(d["max_active"] != 32 for d in deployments.values())):
            raise ValueError("Expected historical 4-7 MTP3 / 0-3 Orthrus C32 comparison")
        fields = tuple(key for key in fields if key != "physical_cards")
    if allow_slot_difference:
        if (set(selected) != {"mtp3", "orthrus"} or
                (deployments["mtp3"]["max_active"], deployments["orthrus"]["max_active"]) != (32, 8)):
            raise ValueError("Expected the explicit 32-slot MTP3 / 8-slot Orthrus comparison")
        fields = tuple(key for key in fields if key != "max_active")
    for arm in selected:
        if any(deployments[arm][key] != deployments[reference][key] for key in fields):
            raise ValueError(f"Unmatched AgentX deployment: {arm}")
    traces = {arm: read_json(root / arm / "trace.json") for arm in selected}
    if any(trace != traces[reference] for trace in traces.values()):
        raise ValueError("AgentX services used different trace manifests")
    cells = {}
    for arm in selected:
        for cell in sorted((root / arm).glob("c[0-9]*")):
            receipt = read_json(cell / "validation.json")
            profile = cell / "aiperf/profile_export_aiperf.json"
            data = read_json(profile) if profile.is_file() else {}
            keys = ("output_token_throughput", "time_to_first_token", "inter_token_latency",
                    "request_latency", "time_per_output_token", "request_count", "error_request_count", "cancelled_request_count",
                    "overall_usage_prompt_cache_read_pct", "context_overflow_count")
            cells.setdefault(cell.name, {})[arm] = dict(
                validation=receipt, metrics={key: data[key] for key in keys if key in data},
            )
            if receipt.get("fixed_tree_replay") and receipt.get("fixed_validation"):
                metrics = cells[cell.name][arm]["metrics"]
                metrics["aiperf_output_token_throughput"] = metrics.get("output_token_throughput")
                metrics["output_token_throughput"] = {
                    "avg": receipt["fixed_validation"]["output_tok_s"], "unit": "tokens/s"}
            tpot = tpot_metrics(cell)
            if tpot is not None:
                cells[cell.name][arm]["metrics"]["time_per_output_token"] = tpot
            cells[cell.name][arm]["runtime_samples"] = runtime_samples(cell)
            if arm in ("orthrus", "mtp3"):
                cells[cell.name][arm]["acceptance"] = acceptance(cell, arm)
            if arm == "mtp3":
                if native_mtp.enabled():
                    try:
                        before, after = (native_mtp.counters(read_json(cell / f"metrics-{boundary}.txt"))
                                         for boundary in ("before","after"))
                        cells[cell.name][arm]["runtime_checks"] = {
                            k: after[k]-before[k] for k in ("errors","cancelled","target_replay_mismatches","prefix_fallbacks")
                            if k in before and k in after}
                    except (OSError, KeyError, ValueError, TypeError):
                        pass
                else:
                    cells[cell.name][arm]["preemptions"] = mtp_counter(cell, "vllm:num_preemptions")
            if arm == "orthrus":
                try:
                    before, after = (read_json(cell / f"metrics-{boundary}.txt")["tp4"]
                                     for boundary in ("before", "after"))
                    cells[cell.name][arm]["runtime_checks"] = {
                        key: after[part][key] - before[part][key]
                        for part, key in (("speculative", "nonfinite_fallbacks"),
                                          ("speculative", "capacity_fallbacks"), ("cache", "decode_grant_stalls"))
                        if key in before.get(part, {}) and key in after.get(part, {})
                    }
                except (OSError, KeyError, TypeError, ValueError):
                    pass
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
        deployments=deployments, trace=traces[reference], cells=cells, orthrus_gain_pct=gains,
        comparison_scope="orth_only" if orth_only else "historical_cross_quartet" if historical_cross_quartet else "same_cards",
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path)
    parser.add_argument("--summarize", type=Path)
    parser.add_argument("--allow-slot-difference", action="store_true")
    parser.add_argument("--historical-cross-quartet", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--deployment", type=Path)
    parser.add_argument("--aiperf")
    parser.add_argument("--url")
    parser.add_argument("--concurrency")
    args = parser.parse_args()
    if args.prepare:
        prepare_trace(args.prepare)
    elif args.summarize:
        summarize(args.summarize, allow_slot_difference=args.allow_slot_difference,
                  historical_cross_quartet=args.historical_cross_quartet)
    else:
        run(args)


if __name__ == "__main__":
    main()
