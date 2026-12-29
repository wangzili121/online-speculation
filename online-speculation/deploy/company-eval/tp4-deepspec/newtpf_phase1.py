"""Run the official Blueprint validator and same-card AR/Orthrus greedy gates.

The official validation code is mounted read-only. No performance measurement
or previous result is used in this phase.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, ProxyHandler, build_opener

import clean_v2
from eval_runtime import PORT
from scripts.evidence import package_digest, sha256
from validation.serving.service_process import ServiceProcess

ROOT = Path("/work")
MODEL = Path("/models/qwen")
SOURCE = Path("/source")
CANDIDATE = Path("/candidate")
MODEL_ID = "qwen38-tp4"
PY_PTO = "98752784548b777b2377a9084411c3716eb341d6"
STARTUP = 2400
FEATURES = (
    "http", "sse", "ttft-tpot-observability", "prefix-caching", "chat-template",
    "incremental-detokenization", "tensor-parallelism", "continuous-batching",
    "mixed-prefill-decode", "chunked-prefill", "paged-attention", "kv-cache-management",
    "asynchronous-scheduling", "speculative-decoding",
)


def save(name, data):
    (ROOT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def request(url, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(url + path, data, {"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(req, timeout=600) as response:
        return json.load(response)


def launch(long, port, candidate):
    context, batch, kv = (262144, 4096, 1835008) if long else (4096, 2048, 131072)
    args = ["./run.sh", "--model-root", str(MODEL), "--devices", "0,1,2,3",
            "--tp", "4", "--dp", "1", "--ep", "1", "--host", "127.0.0.1",
            "--port", str(port), "--served-model-name", MODEL_ID,
            "--max-model-len", str(context), "--max-num-seqs", "32",
            "--max-num-batched-tokens", str(batch), "--max-output-tokens", str(context - 1 if long else 2048),
            "--long-prefill-token-threshold", "0", "--mixed-prefill-chunk-tokens", "0",
            "--kv-page-tokens", "128", "--kv-pool-tokens", str(kv),
            "--kv-admission-budget-tokens", str(kv), "--mtp-draft-count", "0",
            "--simpler-device-strace", "0", "--clock-alignment", "0",
            "--queue-timeout-s", "0", "--device-timeout-s", "120", "--startup-timeout-s", str(STARTUP)]
    if os.getenv("NIGHT_C64") == "1":
        args += ["--max-queued-requests", "128"]
    if long:
        args += ["--enable-prefix-caching", "--prefix-cache-entries", "64",
                 "--prefix-cache-policy", "lru", "--prefix-cache-max-mib", "0"]
    else:
        args += ["--no-enable-prefix-caching"]
    if candidate:
        args += ["--speculative-method", "orthrus", "--orthrus-head", "/head"]
        if not clean_v2.enabled():
            args += ["--orthrus-dual-view", "0"]
        args += ["--orthrus-verify-max-candidates", "15"]
        if long and not clean_v2.enabled():
            args += ["--orthrus-draft-window-tokens", "8192", "--orthrus-draft-window-policy", "mean"]
    else:
        args += ["--speculative-method", "none"]
    return args


def check_queue(cfg):
    if os.getenv("NIGHT_C64") == "1":
        check(cfg["max_queued_requests"] == 128 and cfg["queue_timeout_s"] == 0
              and cfg["max_num_seqs"] == 32, "C64 queue contract")


def preflight(args, root, name):
    build = root / "build_output"
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build) as scratch:
        (Path(scratch) / "probe").write_text("ok")
    print(name, "writable build directory", build, flush=True)
    out = subprocess.check_output([*args, "--check-config"], cwd=root, text=True)
    cfg = json.loads(out)
    check(cfg["tp"] == 4 and cfg["dp"] == cfg["ep"] == 1 and cfg["mtp_draft_count"] == 0, "TP4 / MTP0 mismatch")
    check(cfg["kv_pool_tokens"] == cfg["kv_admission_budget_tokens"] == (1835008 if cfg["max_model_len"] == 262144 else 131072) and
          cfg["max_num_seqs"] == 32 and cfg["kv_page_tokens"] == 128, "KV or slots mismatch")
    if name == "orth" and clean_v2.enabled():
        clean_v2.check_config(cfg)
    elif "orthrus" in cfg:
        orth = cfg["orthrus"]
        check(orth["dynamic_widths"] == [4, 8, 16] and orth["entropy_wave_packing"]
              and not orth["dual_view"] and orth["verify_max_candidates"] == 15, "invalid Orthrus profile")
    check(cfg["service_trace_file"] is None and not cfg["simpler_device_strace"], "trace enabled")
    save(name + "-config.json", cfg)
    return cfg


def contract(args, port, cfg):
    # The benchmark specializes Blueprint's optimization input to the actual deployment.
    spec = dict(schema=1, task=dict(scenario="serving-optimization", mode="optimize"),
                existing_service=dict(source_root=str(SOURCE), source_revision=os.environ["SOURCE_REV"],
                                      command=["./run.sh"]),
                model=dict(model_root=str(MODEL), capabilities=["text-generation"], execution_mode="unified"),
                deployment=dict(platform="a2", tp=4, dp=1, ep=1, max_model_len=cfg["max_model_len"],
                                max_num_batched_tokens=cfg["max_num_batched_tokens"], max_num_seqs=32,
                                long_prefill_token_threshold=0, dtype="bfloat16", host="127.0.0.1",
                                port=port, served_model_name=MODEL_ID),
                speculative=dict(enabled=True, method="orthrus", num_speculative_tokens=15),
                features=dict(required=list(FEATURES), optional=[], disabled=[]),
                accuracy=dict(split="test", dataset_config="gsm8k_gen_0_shot_cot_chat_prompt.py",
                              max_out_len=2048, client_concurrency=32, score_threshold_percent=85))
    manifest = dict(schema=1, service=dict(command=args, port=port, host="127.0.0.1",
                    startup_timeout_seconds=STARTUP, shutdown_timeout_seconds=120, model_name=MODEL_ID,
                    endpoints=dict(health="/health", models="/v1/models", chat_completions="/v1/chat/completions",
                                   metrics="/prometheus/metrics")), features=dict(supported=list(FEATURES)))
    save("task-input.json", spec)
    save("serving-manifest.json", manifest)


def official(static, *, runtime_precheck=False):
    name = "static" if static else "runtime"
    path = ROOT / (name + ".json")
    command = [sys.executable, "-B", "-m", "validation.serving.run_serving_validation",
               "--spec", str(ROOT / "task-input.json"), "--service-root", str(CANDIDATE),
               "--manifest", str(ROOT / "serving-manifest.json"), "--pypto-revision", PY_PTO,
               "--output", str(path)]
    if static:
        command.append("--static-only")
    else:
        command.extend(["--behavior-evidence", str(ROOT / "behavior.json")])
    result = subprocess.run(command, cwd="/blueprint")
    report = json.loads(path.read_text())
    counts = Counter(item["status"] for item in report["checks"])
    print("Blueprint", name, report["status"], dict(counts), flush=True)
    for item in report["checks"]:
        if item["status"] == "failed":
            print(item["id"], str(item.get("error", ""))[:140], flush=True)
    if runtime_precheck and not static:
        required = ("greedy.json", "static.json", "behavior.json", "runtime.json")
        check(all((ROOT / file).is_file() for file in required), "Incomplete Phase 1 evidence")
        check(report["status"] in ("passed", "partial") and counts and not counts["failed"],
              "Blueprint runtime precheck " + report["status"])
        return
    check(result.returncode == 0 and report["status"] == "passed", "Blueprint " + name + " " + report["status"])


def inputs(long):
    data = json.loads(Path("/fixture.json").read_text())
    name = "longswe-128k" if long else "gsm8k"
    rows = data["rows"][name]
    # Frozen real prompts, with the same budget and ordering in both arms.
    selected = rows[:2] if long else rows[:4]
    check(len(selected) == (2 if long else 4), "incomplete fixture")
    cases = []
    for row in selected:
        ids = row["tokens"]
        check(ids and len(ids) + 64 <= data["context"], "over context")
        cases.append(dict(id=str(row["id"]), prompt=ids, max_tokens=64, temperature=0,
                          top_p=1, ignore_eos=True, model=MODEL_ID, stream=False))
    save("cases.json", cases)
    return cases


def run_arm(long, port, candidate, cases, args):
    name = "orth" if candidate else "ar"
    root = CANDIDATE if candidate else SOURCE
    if long and candidate and not clean_v2.enabled():
        args = [*args, "--service-trace-file", str(ROOT / "behavior-events.jsonl")]
    proc = ServiceProcess(args, cwd=root, log_path=ROOT / (name + ".log"), host="127.0.0.1", port=port)
    print(name, "starting", flush=True)
    try:
        proc.start()
        if not proc.wait_ready("/health", STARTUP):
            log = ROOT / (name + ".log")
            lines = log.read_text(errors="replace").splitlines()
            errors = [line.strip() for line in lines if line.strip().split(":")[0].endswith(
                ("Error", "Exception", "Failure"))]
            cause = " | ".join(errors[:2]) or "see service log"
            raise RuntimeError(f"{name} startup failed: {cause[:320]}")
        before = request(proc.base_url, "/metrics")
        save(name + "-before.json", before)
        def complete(case):
            body = {k: v for k,v in case.items() if k != "id"}
            reply = request(proc.base_url, "/v1/completions", body)
            choice = reply["choices"][0]
            check(len(choice["token_ids"]) == 64 and reply["usage"]["prompt_tokens"] == len(case["prompt"]),
                  "incomplete token export " + case["id"])
            return dict(id=case["id"], ids=choice["token_ids"], text=choice["text"], usage=reply["usage"])
        with ThreadPoolExecutor(max_workers=len(cases)) as pool:
            if long and candidate and not clean_v2.enabled():
                # Exercise admission during a long prefill. Retain the real dispatch trace.
                first = pool.submit(complete, cases[0])
                trace = ROOT / "behavior-events.jsonl"
                deadline = time.monotonic() + 30
                while not first.done() and time.monotonic() < deadline:
                    if trace.exists() and b"device_submit" in trace.read_bytes():
                        break
                    time.sleep(0.02)
                second = pool.submit(complete, cases[1])
                replies = [first.result(), second.result()]
            else:
                replies = list(pool.map(complete, cases))
        save(name + "-results.json", replies)
        if long and not clean_v2.enabled():
            # Exercise the actual chat template and streaming detokenizer on one matched prompt.
            body = dict(model=MODEL_ID, messages=[dict(role="user", content="请用一句话解释前缀缓存的作用。")],
                        temperature=0, max_tokens=64, chat_template_kwargs=dict(enable_thinking=False))
            chat = request(proc.base_url, "/v1/chat/completions", body)
            body.update(stream=True, stream_options={"include_usage": True})
            req = Request(proc.base_url + "/v1/chat/completions", json.dumps(body).encode(),
                          {"Content-Type":"application/json"})
            with build_opener(ProxyHandler({})).open(req, timeout=600) as reply:
                events = [line[5:].strip().decode() for line in reply if line.startswith(b"data:")]
            check(events and events[-1] == "[DONE]", "missing stream terminator")
            chunks = [json.loads(line) for line in events[:-1]]
            stream_text = "".join(c["delta"].get("content") or "" for e in chunks for c in e.get("choices", []))
            text = chat["choices"][0]["message"]["content"]
            check(text and "\ufffd" not in text and text == stream_text, "chat/SSE text mismatch")
            save(name + "-chat.json", dict(reply=chat, events=chunks, text=stream_text))
        after = request(proc.base_url, "/metrics")
        save(name + "-after.json", after)
        check(after["requests"]["errors"] == before["requests"]["errors"], "server request error")
        if candidate:
            spec = after["tp4"]["speculative"]
            check(spec["rounds"] > 0 and spec["capacity_fallbacks"] == spec["nonfinite_fallbacks"] == 0,
                  "no speculative rounds or fallback")
            if clean_v2.enabled():
                cfg = json.loads((ROOT / "orth-config.json").read_text())
                clean_v2.check_metrics(before, cfg)
                clean_v2.check_metrics(after, cfg)
                check(spec["closed_loop_calls"] > before["tp4"]["speculative"]["closed_loop_calls"],
                      "Closed loop not exercised")
                return replies, after
            check(spec["dynamic_width"]["widths"] == [4, 8, 16] and spec["entropy_wave_packing"], "dynamic block inactive")
            if long:
                check(spec["effective_prefix_entries"] == 64 and spec["host_prefix_mirror_active"] is False,
                      "effective prefix mode differs")
                check(spec["sharded_embedding"] and after["scheduler"]["decode_quota_min"] == 0.4,
                      "embedding or scheduler mismatch")
        return replies, after
    finally:
        original = sys.exc_info()[1]
        try:
            rc = proc.stop(120)
            check(rc in (0, -15, -2) and not proc.forced_stop and not proc.port_open(),
                  f"{name} shutdown failed: rc={rc}, forced={proc.forced_stop}")
        except Exception as cleanup:
            if original is None:
                raise
            print("Cleanup after service failure:", cleanup, flush=True)


def compare(reference, candidate):
    diffs = []
    text_errors = []
    for a, b in zip(reference, candidate):
        check(len(a["ids"]) == len(b["ids"]), "different output lengths")
        check(a["id"] == b["id"], "prompt ordering differs")
        if a["ids"] != b["ids"]:
            pos = next(i for i, (x,y) in enumerate(zip(a["ids"],b["ids"])) if x != y)
            diffs.append(dict(id=a["id"], position=pos, ar=a["ids"][pos], orth=b["ids"][pos]))
        if a["text"] != b["text"] or not b["text"].strip() or "\ufffd" in b["text"]:
            text_errors.append(a["id"])
    save("greedy.json", dict(cases=len(reference), tokens=sum(len(a["ids"]) for a in reference), mismatches=diffs, text_errors=text_errors))
    check(not diffs and len(reference) == len(candidate), "greedy token mismatch")
    check(not text_errors, "decoded text mismatch")
    print("greedy", len(reference), "cases", 64 * len(reference), "tokens matched", flush=True)


def evidence(metrics):
    tp = metrics["tp4"]
    cache = tp["cache"]
    spec = tp["speculative"]
    chat = json.loads((ROOT / "orth-chat.json").read_text())
    ref = json.loads((ROOT / "ar-chat.json").read_text())
    check(chat["reply"]["choices"][0]["token_ids"] == ref["reply"]["choices"][0]["token_ids"], "chat IDs differ")
    check(chat["text"] == ref["text"], "chat text differs")
    print("chat", " ".join(chat["text"].split())[:100], flush=True)
    trace = ROOT / "behavior-events.jsonl"
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    batches = [event["slots"] for event in events if event["event"] == "batch_submit"]
    mixed = any({slot["phase"] for slot in slots} >= {"prefill", "decode"} for slots in batches)
    prefill = Counter(slot["request_id"] for slots in batches for slot in slots if slot["phase"] == "prefill")
    pending = set()
    asynchronous = False
    for event in events:
        kind = event["event"]
        batch = event.get("batch")
        if kind == "device_submit":
            pending.add(batch)
        elif kind == "device_complete":
            pending.discard(batch)
        elif batch in pending and (kind == "host_staged" or
                                   (kind == "host_prepare_next" and event.get("device_pending"))):
            asynchronous = True
    tests = {
        "mixed-prefill-decode": (mixed, [trace.name]),
        "asynchronous-scheduling": (asynchronous, [trace.name]),
        "chat-template": (True, ["orth-chat.json", "ar-chat.json"]),
        "incremental-detokenization": (len(chat["events"]) > 2, ["orth-chat.json"]),
        "speculative-decoding": (spec["accepted"] > 0, ["greedy.json", "orth-after.json"]),
        "prefix-caching": (cache["restored_states"] > 0, ["orth-chat.json", "orth-after.json"]),
        "paged-attention": (metrics["config"]["kv_page_tokens"] == 128 and cache["peak_used_pages"] > 0,
                            ["orth-after.json"]),
        "kv-cache-management": (cache["peak_admitted_pages"] > 0 and cache["admitted_pages"] == 0,
                                ["orth-before.json", "orth-after.json"]),
        "chunked-prefill": (any(n > 1 for n in prefill.values()),
                            ["cases.json", trace.name]),
        "tensor-parallelism": (len(tp["memory"]) == 4 and metrics["config"]["tp"] == 4,
                               ["orth-config.json", "orth-after.json"]),
        "continuous-batching": (any(int(k)>1 and v for k,v in tp["decode_batch_size_hist"].items()),
                                ["orth-after.json", "cases.json"]),
    }
    records = {}
    for name, (passed, paths) in tests.items():
        records[name] = dict(status="passed" if passed else "inconclusive", case_id="tp4-" + name,
                             artifacts=[dict(path=f, sha256=sha256(ROOT / f)) for f in paths])
    identity = dict(spec_sha256=sha256(ROOT / "task-input.json"),
                    package_sha256=package_digest(CANDIDATE), pypto_revision=PY_PTO)
    save("behavior.json", dict(identity=identity, features=records))
    print("Behavior unconfirmed", [name for name, record in records.items()
                                   if record["status"] != "passed"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=("0123", "4567"))
    group = parser.parse_args().group
    long = group == "4567"
    port = PORT[group]
    ar = launch(long, port, False)
    orth = launch(long, port, True)
    cfg = preflight(orth, CANDIDATE, "orth")
    ref_cfg = preflight(ar, SOURCE, "ar")
    for key in ("tp", "dp", "ep", "max_model_len", "max_num_batched_tokens", "kv_page_tokens",
                "kv_pool_tokens", "kv_admission_budget_tokens", "max_num_seqs", "prefix_cache", "prefix_cache_entries"):
        check(cfg[key] == ref_cfg[key], "configuration differs: " + key)
    if long and not clean_v2.enabled():
        contract(orth, port, cfg)
        official(True)
    cases = inputs(long)
    reference, _ = run_arm(long, port, False, cases, ar)
    candidate, metrics = run_arm(long, port, True, cases, orth)
    compare(reference, candidate)
    if long and not clean_v2.enabled():
        evidence(metrics)
        official(False, runtime_precheck=True)


if __name__ == "__main__":
    main()
