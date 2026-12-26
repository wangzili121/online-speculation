"""Run the real article_summary CLI, C1, on the two pinned node7 TP4 services."""
import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import newtpf_node7 as node

GROUPS = {"0123": "mtp3", "4567": "orthrus"}
WORK = node.WORK
read, require = node.read, node.require


def mtp3_source():
    repo = node.STATE / ("serving-" + node.initial.MTP3)
    if not repo.exists():
        with tempfile.TemporaryDirectory(dir=node.STATE) as tmp:
            source = Path(tmp) / "checkout"
            subprocess.run(["git", "init", "-q", str(source)], check=True)
            subprocess.run(["git", "-C", str(source), "-c", "http.version=HTTP/1.1",
                            "fetch", "--depth", "1", "https://github.com/co-agent-serving/Qwen3.8-27B.git",
                            node.initial.MTP3], check=True)
            subprocess.run(["git", "-C", str(source), "checkout", "-q", "--detach", node.initial.MTP3], check=True)
            source.rename(repo)
    require(node.initial.command("git", "-C", str(repo), "rev-parse", "HEAD") == node.initial.MTP3, "MTP3 revision")
    root = repo / node.SOURCE.name
    subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", root.name], check=True)
    require(not node.initial.command("git", "-C", str(repo), "ls-files", "-o", "--exclude-standard",
                                     "--", root.name + "/serving"), "untracked MTP3 code")
    return root


def freeze_inputs(root, *, include_mtp=True):
    client = Path((WORK / "latest-article-client.txt").read_text().strip()) / "deps"
    require((client / "article_summary/cli.py").is_file(), "Missing installed article_summary client")
    files = sorted((WORK.parent / "article_summary/articles").rglob("*.json"), key=lambda f: (f.stat().st_size, f.name))
    require(len(files) == 50, "Expected 50 articles, found %d" % len(files))
    records = {}
    folder = root / "input"
    for name in ("probe", "rest"):
        (folder / name).mkdir(parents=True)
    for index, src in enumerate(files):
        dst = folder / ("probe" if index == 0 else "rest") / src.name
        require(not dst.exists(), "Duplicate filename")
        shutil.copyfile(src, dst)
        data = read(dst)
        key = str(data["id"])
        require(key not in records and isinstance(data["cotent"], str) and data["cotent"].strip(), "Invalid article")
        records[key] = dict(file=src.name, sha256=node.plan.sha256(dst))
    node.freeze(root / "inputs.json", records)
    node.freeze(root / "client.json", {p.name: node.plan.sha256(p) for p in (client/"article_summary").glob("*.py")})
    print("50 articles frozen, C1, 0123 MTP3 / 4567 Orthrus", flush=True)
    return dict(client=client, input=folder, mtp3=mtp3_source() if include_mtp else None)


def normalize(body):
    """Keep the original schema and parser. Adapt only the TP4 tool protocol."""
    choice = body.get("tool_choice")
    if body.get("tools"):
        if choice not in (None, "none", "auto"):
            body["tool_choice"] = "auto"
        for tool in body["tools"]:
            if tool.get("function", {}).get("strict"):
                tool["function"].pop("strict")
    elif choice not in (None, "none"):
        raise ValueError("tool_choice supplied without tools")
    require(body.get("temperature", 0) == 0, "Expected greedy temperature=0")
    return body


def client_batch(folder):
    import httpx
    from article_summary.cli import main
    original = httpx.Client.send
    output = Path("/work/output") / folder
    output.mkdir(parents=True)
    log = Path("/work/http.jsonl")
    base = os.environ["LLM_BASE_URL"]

    def send(client, req, *args, **kwargs):
        require(str(req.url) == base + "/chat/completions", "Unexpected client endpoint")
        body = json.loads(req.content)
        old = body.get("tool_choice")
        normal = normalize(body)
        require(not normal.get("stream"), "Expected non-streaming article client")
        headers = dict(req.headers)
        headers.pop("content-length", None)
        req = httpx.Request(req.method, req.url, headers=headers, json=normal, extensions=req.extensions)
        before = time.monotonic()
        response = original(client, req, *args, **kwargs)
        response.read()
        data = response.json()
        record = dict(code=response.status_code, seconds=time.monotonic()-before,
                      old_choice=old if isinstance(old, str) else type(old).__name__,
                      choice=normal.get("tool_choice"), tools=len(normal.get("tools") or []),
                      usage=data.get("usage"), metrics=data.get("metrics"))
        if response.is_error:
            record["error"] = str(data.get("error", data))[:160]
        if os.getenv("ARTICLE_JOB") == "A" and response.status_code == 200:
            choice = data["choices"][0]
            response_body = choice["message"]
            tools = [item["function"] for item in response_body.get("tool_calls") or []]
            record.update(body=normal, text=response_body.get("content"), functions=tools,
                          ids=choice["token_ids"])
        with log.open("a") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        return response

    httpx.Client.send = send
    sys.argv = ["article-summary", "batch", "--input-dir", "/input/" + folder,
                "--output-dir", str(output), "--concurrency", "1"]
    try:
        return main()
    finally:
        httpx.Client.send = original


def outcomes(root):
    rows = {}
    for path in (root / "output").rglob("*.summary.json"):
        obj = read(path)
        key = str(obj["id"])
        require(key not in rows, "duplicate result")
        rows[key] = obj
    return rows


def valid(row):
    return (bool(row.get("analysis")) and not row.get("error") and
            row.get("status") not in ("failed", "error") and
            "\ufffd" not in json.dumps(row["analysis"], ensure_ascii=False))


def stats(root, before, after, elapsed, arm):
    import native_mtp
    def get(m):
        return native_mtp.counters(m) if arm == "mtp3" else m["tp4"]["speculative"]
    a, b = get(before), get(after)
    rounds = b["rounds"] - a["rounds"]
    require(rounds > 0, "No speculation observed")
    rows = outcomes(root)
    calls = [json.loads(s) for s in (root/"http.jsonl").read_text().splitlines()]
    good = [r for r in calls if r["code"] == 200]
    def avg(key):
        values = [r["metrics"][key] for r in good if r.get("metrics") and r["metrics"].get(key) is not None]
        return round(statistics.mean(values), 2) if values else None
    tokens = sum(r["usage"]["completion_tokens"] for r in good)
    return dict(arm=arm, successful=sum(valid(v) for v in rows.values()), records=len(rows),
                errors=sum(r["code"] != 200 for r in calls), calls=len(calls), tokens=tokens,
                seconds=round(elapsed, 2), tok_s=round(tokens/elapsed, 2),
                accepted=round((b["accepted"]-a["accepted"])/rounds, 3),
                ttft_ms=avg("ttft_ms"), tpot_ms=avg("tpot_ms"),
                retries=sum(int(v.get("retries") or 0) for v in rows.values()))


def worker(group):
    from newtpf_phase1 import launch, request, STARTUP, ServiceProcess
    import native_mtp
    arm = GROUPS[group]
    orth = arm == "orthrus"
    port = 39070 if orth else 38070
    root = Path("/work")
    service = Path("/candidate" if orth else "/source")
    args = launch(True, port, orth)
    if not orth:
        index = args.index("--speculative-method")
        del args[index:index+2]
        args[args.index("--mtp-draft-count")+1] = "3"
    (service / "build_output").mkdir()
    config = json.loads(subprocess.check_output([*args, "--check-config"], cwd=service, text=True))
    require(config["mtp_draft_count"] == (0 if orth else 3) and
            config["kv_pool_tokens"] == config["kv_admission_budget_tokens"] == 1835008 and
            config["max_model_len"] == 262144 and config["max_num_seqs"] == 32 and
            config["prefix_cache_entries"] == 64, "Profile mismatch")
    node.freeze(root / "config.json", config)
    proc = ServiceProcess(args, cwd=service, log_path=root/"server.log", host="127.0.0.1", port=port)
    print(arm, os.environ["SOURCE_REV"], "starting", flush=True)
    try:
        proc.start()
        require(proc.wait_ready("/health", STARTUP), "Failed to start, see server.log")
        before = request(proc.base_url, "/metrics")
        if orth:
            spec = before["tp4"]["speculative"]
            require(spec["dynamic_width"]["widths"] == [4,8,16] and spec["entropy_wave_packing"]
                    and spec["effective_prefix_entries"] == 64 and not spec["host_prefix_mirror_active"],
                    "Orthrus runtime mismatch")
        else:
            native_mtp.counters(before)
        node.freeze(root / "before.json", before)
        print(arm, "ready, first article", flush=True)
        start = time.monotonic()
        for folder in ("probe", "rest"):
            env = dict(os.environ, PYTHONPATH="/client:/eval", PYTHONNOUSERSITE="1")
            for key in list(env):
                if key.lower() in ("http_proxy", "https_proxy", "all_proxy"):
                    del env[key]
            with (root/"client.log").open("a") as log:
                result = subprocess.run([sys.executable, "-B", "/eval/newtpf_articles.py", "client", folder],
                                        env=env, stdout=log, stderr=subprocess.STDOUT)
            rows = outcomes(root)
            errors = [str(v.get("error") or v.get("status"))[:150] for v in rows.values() if not valid(v)]
            if errors:
                print(arm, "first invalid result", errors[0], flush=True)
            expected = 1 if folder == "probe" else 50
            require(result.returncode == 0 and len(rows) == expected and not errors,
                    f"{arm} {folder} failed: {len(rows)} saved, {len(errors)} invalid; see client.log")
            if folder == "probe":
                calls = [json.loads(s) for s in (root/"http.jsonl").read_text().splitlines()]
                require(calls and all(r["code"] == 200 for r in calls), "Failed HTTP probe")
                print(arm, "first article valid; starting remaining 49", flush=True)
        elapsed = time.monotonic() - start
        after = request(proc.base_url, "/metrics")
        node.freeze(root / "after.json", after)
        summary = stats(root, before, after, elapsed, arm)
        if orth:
            spec = after["tp4"]["speculative"]
            require(spec["capacity_fallbacks"] == spec["nonfinite_fallbacks"] == 0, "Orthrus fallback")
        else:
            require(native_mtp.counters(after).get("target_replay_mismatches") == 0, "MTP3 replay mismatch")
        node.freeze(root/"summary.json", summary)
        print(arm, summary, flush=True)
        require(summary["errors"] == 0, "HTTP errors during batch")
    finally:
        rc = proc.stop(120)
        if proc.forced_stop or proc.port_open() or rc not in (0, -15, -2):
            print("shutdown", rc, proc.forced_stop, flush=True)
            if sys.exc_info()[1] is None:
                raise RuntimeError("service shutdown incomplete")


def run(root, *, bundle=None):
    host = "node8" if bundle is not None else "node7"
    require(node.initial.command("hostname", "-s") == host, "Expected " + host)
    os.environ.update(CORE_PR27="1", CORE_PR28="1", CORE_MTP_BACKEND="pypto")
    lock_dir = bundle if bundle is not None else node.ROOT
    with (lock_dir/".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        node.initial.idle()
        if bundle is None:
            inputs = freeze_inputs(root)
            head, image = node.stage()
        else:
            from newtpf_node8 import prepare_node8
            inputs, head, image = prepare_node8(bundle, root)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(node.group, group, head, image, None, root, articles=inputs) for group in GROUPS]
            codes = [task.result() for task in tasks]
        node.initial.idle()
        require(codes == [0,0], "Article run incomplete; inspect group logs")
        a, b = [outcomes(root/g) for g in GROUPS]
        require(a.keys() == b.keys() == read(root/"inputs.json").keys(), "article IDs differ")
        equal = sum(a[k]["analysis"] == b[k]["analysis"] for k in a)
        base, orth = [read(root / g / "summary.json") for g in GROUPS]
        report = dict(mtp3=base, orthrus=orth, equal_analysis=equal,
                      relative_tps_pct=round(100*(orth["tok_s"]/base["tok_s"]-1), 2),
                      relative_wall_pct=round(100*(orth["seconds"]/base["seconds"]-1), 2))
        node.freeze(root/"comparison.json", report)
        print("PASS", report, flush=True)


def progress(root):
    if (root/"driver.log").exists():
        lines = (root/"driver.log").read_text(errors="replace").splitlines()
        if lines:
            print("driver", lines[-1][:200])
    for g, arm in GROUPS.items():
        p = root/g
        print(arm, "valid", sum(valid(r) for r in outcomes(p).values()), "/50")
        for log in ("driver.log","client.log"):
            path = p / log
            if path.exists():
                lines = path.read_text(errors="replace").splitlines()
                if lines:
                    print(lines[-1][:200])
        if (p/"server.log").exists() and not (p/"before.json").exists():
            lines = (p/"server.log").read_text(errors="replace").splitlines()
            errors = [s for s in lines if "Error:" in s and "Traceback" not in s]
            if lines:
                print("server", (errors[-1] if errors else lines[-1])[:190])
        if (p/"http.jsonl").exists():
            rows = [json.loads(s) for s in (p/"http.jsonl").read_text().splitlines() if s.endswith("}")]
            if rows:
                r = rows[-1]
                print("HTTP", len(rows), "400", sum(x["code"]==400 for x in rows),
                      "last", r["code"], "tool_choice", r["old_choice"], "->", r["choice"], r.get("error","")[:120])
        if (p/"summary.json").exists():
            print(read(p/"summary.json"))
    if (root/"comparison.json").exists():
        info = read(root/"comparison.json")
        print("equal", info["equal_analysis"], "/50, tok/s delta%", info["relative_tps_pct"],
              "wall delta%", info["relative_wall_pct"])


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=(*GROUPS, "run", "progress", "client"))
    parser.add_argument("value", nargs="?")
    args = parser.parse_args(argv)
    if args.mode in GROUPS:
        if args.value is not None:
            parser.error("Group workers take only the group name")
        worker(args.mode)
    elif args.value is None:
        parser.error("Expected a directory or batch name")
    elif args.mode == "client":
        return client_batch(args.value)
    elif args.mode == "run":
        run(Path(args.value))
    else:
        progress(Path(args.value))


if __name__ == "__main__":
    sys.exit(main())
