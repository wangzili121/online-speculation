"""Phase 1 follow-up for the separate-dispatch TP4 service on node7."""
import fcntl
import json
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor

MIXED = "mixed-prefill-decode"
BATCHING = "continuous-batching"


def load(path):
    return json.loads(path.read_text())


def check(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def previous(phase):
    for group, size in (("0123", 256), ("4567", 128)):
        g = phase / group
        result = load(g / "greedy.json")
        check(result["tokens"] == size and not result["mismatches"] and not result["text_errors"],
              "Prior greedy comparison failed: " + group)
        metrics = load(g / "orth-after.json")["tp4"]["speculative"]
        check(metrics["capacity_fallbacks"] == metrics["nonfinite_fallbacks"] == 0, "Fallback detected")
    report = load(phase / "4567/runtime.json")
    unresolved = {x["id"]: x["status"] for x in report["checks"] if x["status"] != "passed"}
    print("Original Blueprint", report["status"], unresolved, flush=True)
    check(report["status"] == "partial" and unresolved ==
          {"behavior." + MIXED: "inconclusive", "behavior." + BATCHING: "inconclusive"},
          "Original report has other findings; inspect 4567/runtime.json")


def host():
    import newtpf_node7 as node
    import newtpf_phase0 as init

    check(init.command("hostname", "-s") == "node7", "node7 only")
    phase = node.ROOT / "phase1"
    with (node.ROOT / ".campaign.lock").open("a") as lock:
        print("Waiting for original Phase 1 to release the campaign lock", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous(phase)
        check(not (phase / "pass.json").exists(), "Phase 1 already passed")
        init.idle()
        head, image = node.stage()
        directory = phase / "separate"
        if directory.exists():
            directory.rename(phase / ("separate-incomplete-" + str(time.time_ns())))
        directory.mkdir()
        status = node.group("4567", head, image, None, directory, behavior=True)
        init.idle()
        check(status == 0, "See phase1/separate/4567/driver.log")
        report = load(directory / "4567/runtime.json")
        check(report["status"] == "passed", "Separate contract has not passed")
        node.freeze(phase / "pass.json", dict(phase=1, step=load(head / "conversion.json")["training_step"], status="PASS",
                    execution_mode="separate", original_report="4567/runtime.json",
                    final_report="separate/4567/runtime.json"))
        print("Phase 1 PASS (separate)", flush=True)


def batch_evidence(events):
    batches = [e["slots"] for e in events if e["event"] == "batch_submit"]
    ids = [{slot["request_id"] for slot in slots} for slots in batches]
    mixed = sum(len({slot["phase"] for slot in slots}) > 1 for slots in batches)
    joins = sum(bool(a & b and b - a) for a, b in zip(ids, ids[1:]))
    leaves = sum(bool(a & b and a - b) for a, b in zip(ids, ids[1:]))
    multi = sum(len(x) > 1 for x in ids)
    return dict(batches=len(ids), mixed=mixed, joins=joins, leaves=leaves, multi=multi)


def probe(p, args):
    trace = p.ROOT / "batch-events.jsonl"
    proc = p.ServiceProcess([*args, "--service-trace-file", str(trace)], cwd=p.CANDIDATE,
                            log_path=p.ROOT / "orth.log", host="127.0.0.1", port=p.PORT["4567"])
    cases = load(Path("/prior/0123/cases.json"))[:2]
    check(len(cases) == 2 and cases[0]["prompt"] != cases[1]["prompt"], "Missing distinct prompts")
    for case, limit in zip(cases, (128, 24)):
        case["max_tokens"] = limit
        case.pop("id")
    p.save("batch-inputs.json", cases)
    try:
        proc.start()
        check(proc.wait_ready("/health", p.STARTUP), "Behavior service startup failed")
        def run(case):
            reply = p.request(proc.base_url, "/v1/completions", case)
            check(len(reply["choices"][0]["token_ids"]) == case["max_tokens"], "Incomplete output")
            return reply
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(run, cases[0])
            until = time.monotonic() + 30
            while not first.done() and time.monotonic() < until:
                if trace.is_file() and b'"decode"' in trace.read_bytes():
                    break
                time.sleep(0.01)
            second = pool.submit(run, cases[1])
            p.save("batch-replies.json", [first.result(), second.result()])
        m = p.request(proc.base_url, "/metrics")
        p.save("batch-metrics.json", m)
        spec = m["tp4"]["speculative"]
        check(m["requests"]["errors"] == 0 and spec["capacity_fallbacks"] == spec["nonfinite_fallbacks"] == 0,
              "Error or speculative fallback in behavior probe")
    finally:
        rc = proc.stop(120)
        check(rc in (0, -15, -2) and not proc.forced_stop and not proc.port_open(), "Behavior shutdown failed")
    counts = batch_evidence([json.loads(x) for x in trace.read_text().splitlines()])
    p.save("batch-summary.json", counts)
    print("Batch evidence", counts, flush=True)
    check(counts["mixed"] == 0, "Actual execution contradicts separate mode")
    check(counts["multi"] and counts["joins"] and counts["leaves"], "Continuous batching unconfirmed")


def container():
    import newtpf_phase1 as p
    from scripts.evidence import sha256, package_digest

    prior = Path("/prior/4567")
    spec = load(prior / "task-input.json")
    manifest = load(prior / "serving-manifest.json")
    evidence = load(prior / "behavior.json")
    ident = evidence["identity"]
    check(ident["spec_sha256"] == sha256(prior / "task-input.json") and
          ident["package_sha256"] == package_digest(p.CANDIDATE) and ident["pypto_revision"] == p.PY_PTO,
          "Service or original identity changed")
    args = p.launch(True, p.PORT["4567"], True)
    check(manifest["service"]["command"] == args, "Launch parameters changed")
    check(p.preflight(args, p.CANDIDATE, "orth") == load(prior / "orth-config.json"), "Config mismatch")
    check(spec["model"]["execution_mode"] == "unified", "Unexpected original contract")
    spec["model"]["execution_mode"] = "separate"
    spec["features"]["required"].remove(MIXED)
    spec["features"]["disabled"].append(MIXED)
    manifest["features"]["supported"].remove(MIXED)
    p.save("task-input.json", spec)
    p.save("serving-manifest.json", manifest)
    p.official(True)
    probe(p, args)
    records = evidence["features"]
    del records[MIXED]
    for name, record in records.items():
        if name == BATCHING:
            continue
        check(record["status"] == "passed", "Unresolved prior evidence: " + name)
        for artifact in record["artifacts"]:
            source = prior / artifact["path"]
            check(sha256(source) == artifact["sha256"], "Prior evidence changed")
            artifact["path"] = str(source)
    files = ("batch-events.jsonl", "batch-inputs.json", "batch-replies.json", "batch-metrics.json", "batch-summary.json")
    records[BATCHING] = dict(status="passed", case_id="tp4-join-leave",
        artifacts=[dict(path=f, sha256=sha256(p.ROOT / f)) for f in files])
    ident["spec_sha256"] = sha256(p.ROOT / "task-input.json")
    p.save("behavior.json", evidence)
    p.official(False)


if __name__ == "__main__":
    if sys.argv[1:] == ["4567"]:
        container()
    elif not sys.argv[1:]:
        host()
    else:
        raise SystemExit("Expected no arguments on host or 4567 in container")
