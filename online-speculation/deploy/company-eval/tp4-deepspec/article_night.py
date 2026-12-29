"""Node8 only. Each arm owns one container and one fresh service tree."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from urllib.request import Request, ProxyHandler, build_opener

import clean_v2
import newtpf_articles as client
import newtpf_node7 as node
import native_mtp
from eval_runtime import HEADER, PORT, check_ports, ready, warmup

REV = "3f8396f72017218b81830fa4b0490c4bee045ff7"
BUNDLE = Path("/workspace/models/wangzili/orthrus-eval-work/article50-node8-RJyVM3")
ROOT = Path(__file__).resolve().parent.parent
CLEAN = False
GROUPS = {"0123": (1,4,16), "4567": (8,32)}
ARMS = ("mtp3", "orthrus")
COUNT = 220
require, read, save = node.require, node.read, node.freeze


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def write_lines(path, rows):
    with path.open("x") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)


def cli(root):
    env = dict(os.environ, PYTHONPATH="/client:/eval", PYTHONNOUSERSITE="1")
    for key in list(env):
        if key.lower() in ("http_proxy", "https_proxy", "all_proxy"):
            del env[key]
    with (root/"client.log").open("w") as stream:
        for part in ("probe", "rest"):
            result = subprocess.run([sys.executable,"-B","/eval/newtpf_articles.py","client",part],
                                    env=env,stdout=stream,stderr=subprocess.STDOUT)
            require(result.returncode == 0, "CLI "+part+" failed, see client.log")
    rows = lines(root/"http.jsonl")
    require(rows and all(r["code"] == 200 for r in rows), "CLI HTTP errors")
    require(any(r["tools"] and r["choice"] == "auto" for r in rows), "No auto tools requests")
    for row in rows:
        require(row["usage"]["completion_tokens"] == len(row["ids"]) > 0, "Missing token IDs")
        require("\ufffd" not in json.dumps([row["text"],row["functions"]],ensure_ascii=False), "Invalid text")
    outputs = client.outcomes(root)
    require(len(outputs)==50 and all(client.valid(v) for v in outputs.values()), "Invalid article summaries")
    return rows


def freeze_anchor(source, run):
    source = source.resolve(strict=True)
    path = source / "A/mtp3/0123/http.jsonl"
    identity = read(source / "identity.json")
    require(identity["mtp3"] == node.initial.MTP3, "MTP3 anchor mismatch")
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    require(len(rows) == COUNT, "Expected 220 anchor requests")
    frozen = []
    for i, row in enumerate(rows):
        count = row["usage"]["completion_tokens"]
        body = row["body"]
        require(row["code"] == 200 and type(count) is int and len(row["ids"]) == count > 0
                and body["messages"] and not body.get("stream"), "Invalid anchor " + str(i))
        if body.get("tools"):
            require(body.get("tool_choice") == "auto", "Unexpected tool choice " + str(i))
        frozen.append(dict(body=body, completion_tokens=count))
    dest = run / "frozen-article-requests.jsonl"
    write_lines(dest, frozen)
    save(run / "anchor.json", dict(source=str(source), path=str(path), mtp3=node.initial.MTP3,
                                   sha256=hashlib.sha256(raw).hexdigest(), requests=len(rows),
                                   frozen_sha256=node.plan.sha256(dest)))


def replay(url, frozen, concurrency, arm):
    requests = lines(frozen)
    require(len(requests) == COUNT, "Expected 220 frozen requests")
    namespace = f"article-C{concurrency}-{arm}"
    # 3f8396f disables ignore_eos for tool calls even when the client requests it.

    def send(index):
        row = requests[index]
        limit = row["completion_tokens"]
        payload = dict(row["body"], temperature=0, ignore_eos=True, max_tokens=limit)
        payload.pop("max_completion_tokens", None)
        req = Request(url + "/v1/chat/completions", json.dumps(payload).encode(),
                      {"Content-Type":"application/json", "Authorization":"Bearer local", HEADER:namespace})
        try:
            with build_opener(ProxyHandler({})).open(req, timeout=7200 if concurrency == 64 else 1200) as response:
                require(response.status == 200, "HTTP error")
                data = json.load(response)
            choice = data["choices"][0]
            count = data["usage"]["completion_tokens"]
            require(type(count) is int and len(choice["token_ids"]) == count and 0 < count <= limit,
                    "Invalid token count")
            return dict(index=index, code=200, usage=data["usage"], metrics=data.get("metrics"),
                        ids=choice["token_ids"], limit=limit, completion_tokens=count,
                        finish_reason=choice["finish_reason"], tools=bool(payload.get("tools")),
                        tool_calls_count=len(choice["message"].get("tool_calls") or []))
        except Exception as exc:
            return dict(index=index, code=getattr(exc, "code", 0), error=type(exc).__name__,
                        limit=limit, completion_tokens=None, finish_reason=None, tool_calls_count=None)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(send, range(COUNT)))


def replay_verdict(values):
    require(set(values) == set(ARMS), "Missing arm")
    for arm, result in values.items():
        if (result["status"] != "PASS" or result["tokens"] <= 0 or result["completed"] != COUNT
                or result["requests"] != COUNT or result["errors"] != 0
                or result["server_errors"] != 0 or result["cancelled"] != 0
                or any(result["failures"].values()) or (arm == "orthrus" and result["rounds"] <= 0)):
            return dict(status="FAIL", reason="Counter or request gate: " + arm)
    baseline = values["mtp3"]["tokens"]
    delta = (values["orthrus"]["tokens"] - baseline) / baseline
    return dict(token_delta_pct=delta, status="passed" if abs(delta) <= 0.02 else "review")


def distribution(rows,key):
    vals = sorted(r["metrics"][key] for r in rows if (r.get("metrics") or {}).get(key) is not None)
    if not vals:
        return None
    def quantile(q):
        x = q*(len(vals)-1)
        i = int(x)
        return vals[i]+(x-i)*(vals[min(i+1,len(vals)-1)]-vals[i])
    return [round(v,2) for v in (statistics.mean(vals),quantile(.5),quantile(.95))]


def metrics(rows,begin,end,elapsed,arm):
    good = [r for r in rows if r["code"] == 200]
    tokens = sum(r["usage"]["completion_tokens"] for r in good)
    def counters(snapshot):
        return native_mtp.counters(snapshot) if arm=="mtp3" else snapshot["tp4"]["speculative"]
    a,b = counters(begin),counters(end)
    rounds = b["rounds"]-a["rounds"]
    accepted = b["accepted"]-a["accepted"]
    cached = sum(r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in good)
    prompts = sum(r["usage"]["prompt_tokens"] for r in good)
    keys = ("target_replay_mismatches","prefix_fallbacks","prefix_restore_failures") if arm=="mtp3" else ("capacity_fallbacks","nonfinite_fallbacks")
    failures = {k:b[k]-a[k] for k in keys if k in b and k in a}
    if arm=="orthrus":
        require(set(failures)==set(keys), "Missing fallback counters")
    exact = sum(r.get("limit", len(r["ids"])) == len(r["ids"]) for r in good)
    return dict(requests=len(rows),completed=len(good),errors=len(rows)-len(good),tokens=tokens,
                seconds=elapsed,tok_s=tokens/elapsed,ttft_ms=distribution(good,"ttft_ms"),
                tpot_ms=distribution(good,"tpot_ms"),rounds=rounds,accepted=accepted/rounds if rounds else None,
                prefix_pct=100*cached/prompts if prompts else None,failures=failures,
                exact_len_match=exact, length_diff=len(good)-exact,
                server_errors=end["requests"]["errors"]-begin["requests"]["errors"],
                cancelled=end["requests"]["cancelled"]-begin["requests"]["cancelled"])


def warmup_long(url, namespace):
    # 4096 + 512 spans two prefill chunks and ends on a 128-token page boundary.
    prompt = list(range(1000, 1000 + 4608))
    payload = dict(model="qwen38-tp4", prompt=prompt, temperature=0, ignore_eos=True,
                   max_tokens=16, stream=False)
    req = Request(url + "/v1/completions", json.dumps(payload).encode(),
                  {"Content-Type": "application/json", HEADER: namespace})
    opener = build_opener(ProxyHandler({}))
    hits = []
    for _ in range(2):
        with opener.open(req, timeout=7200 if os.getenv("NIGHT_C64") == "1" else 600) as response:
            usage = json.load(response)["usage"]
        require(usage["prompt_tokens"] == len(prompt) and usage["completion_tokens"] == 16,
                "Incomplete long warmup")
        hits.append(usage["prompt_tokens_details"]["cached_tokens"])
    require(hits[0] == 0 and 0 < hits[1] <= len(prompt), "Long warmup prefix restore failed")
    return dict(namespace=namespace, prompt_tokens=len(prompt), cached_tokens=hits)


def worker(group, root=Path("/work"), service=None):
    from newtpf_phase1 import launch, request, STARTUP, ServiceProcess
    arm, job = os.environ["ARTICLE_ARM"],os.environ["ARTICLE_JOB"]
    orth = arm=="orthrus"
    port = PORT[group]
    service = service or Path("/candidate" if orth else "/source")
    args = launch(True,port,orth)
    if not orth:
        i = args.index("--speculative-method")
        del args[i:i+2]
        args[args.index("--mtp-draft-count")+1]="3"
    (service/"build_output").mkdir()
    cfg = json.loads(subprocess.check_output([*args,"--check-config"],cwd=service,text=True))
    require(cfg["mtp_draft_count"]==(0 if orth else 3) and cfg["max_model_len"]==262144 and
            cfg["kv_pool_tokens"]==cfg["kv_admission_budget_tokens"]==1835008 and
            cfg["max_num_seqs"]==32 and cfg["prefix_cache_entries"]==64 and cfg["prefix_cache_policy"]=="lru" and
            cfg["max_num_batched_tokens"]==4096,"Profile mismatch")
    if job == "C64":
        from newtpf_phase1 import check_queue
        check_queue(cfg)
    if orth and clean_v2.enabled():
        clean_v2.check_config(cfg)
    save(root/"config.json",cfg)
    proc = ServiceProcess(args,cwd=service,log_path=root/"server.log",host="127.0.0.1",port=port)
    print(job,arm,os.environ["SOURCE_REV"],"starting",flush=True)
    try:
        proc.start()
        ready(proc.process, proc.base_url, STARTUP)
        if job != "A":
            namespace = "warmup-" + job
            warmup(proc.base_url, int(job[1:]), namespace)
            save(root/"warmup.json", warmup_long(proc.base_url, namespace))
        begin = request(proc.base_url,"/metrics")
        save(root/"before.json",begin)
        if orth and clean_v2.enabled():
            clean_v2.check_metrics(begin, cfg)
        elif orth:
            spec = begin["tp4"]["speculative"]
            require(spec["dynamic_width"]["widths"]==[4,8,16] and spec["entropy_wave_packing"]
                    and spec["effective_prefix_entries"]==64 and not spec["host_prefix_mirror_active"]
                    and spec["sharded_embedding"] and begin["scheduler"]["decode_quota_min"]==.4,
                    "Orthrus runtime mismatch")
        else:
            native_mtp.counters(begin)
        print(job,arm,"ready",flush=True)
        from contextlib import nullcontext
        monitor = nullcontext()
        if job == "C64":
            from c64_monitor import sample, validate
            monitor = sample(root, proc.base_url)
        with monitor as queue:
            start = time.monotonic()
            rows = cli(root) if job=="A" else replay(proc.base_url, Path("/frozen.jsonl"), int(job[1:]), arm)
            elapsed = time.monotonic()-start
        end = request(proc.base_url,"/metrics")
        save(root/"after.json",end)
        if job!="A":
            write_lines(root/"http.jsonl",rows)
        result = metrics(rows,begin,end,elapsed,arm)
        if job == "C64":
            validate(begin, end)
            result.update(queue)
            result.update(http_429=sum(r["code"] == 429 for r in rows),
                          http_5xx=sum(500 <= r["code"] < 600 for r in rows),
                          timeouts=sum(r.get("error") in ("TimeoutError", "socket.timeout") for r in rows))
        if orth and clean_v2.enabled():
            clean_v2.check_metrics(end, cfg)
            before, after = (m["tp4"]["speculative"] for m in (begin, end))
            for key in ("closed_loop_calls", "closed_loop_hits"):
                result[key] = after[key] - before[key]
            require(result["closed_loop_calls"] > 0, "No closed-loop calls during replay")
        save(root/"summary.json",result)
        require((not orth or result["rounds"]>0) and not any(result["failures"].values()) and not result["server_errors"]
                and not result["cancelled"] and not result["errors"]
                and (job == "A" or result["completed"] == COUNT), "Counter or request gate")
    finally:
        rc = proc.stop(120)
        if proc.forced_stop or proc.port_open() or rc not in (0,-15,-2):
            print("shutdown",rc,proc.forced_stop,flush=True)
            if sys.exc_info()[1] is None:
                raise RuntimeError("Shutdown incomplete")


def sample(group):
    info = node.initial.command("npu-smi","info")
    cards = node.plan.GROUPS[group]
    idle = all(re.search(r"No running processes found in NPU %d\b"%i,info) for i in cards)
    values = {}
    card = None
    for line in info.splitlines():
        match = re.match(r"\|\s*(\d+)\s+\S+\s*\|",line)
        if match:
            card = int(match.group(1))
        if card in cards and re.search(r"\w+:\w+:\w+\.\d",line):
            pair = re.search(r"(\d+)\s*/\s*(\d+)\s*\|\s*$",line)
            if pair:
                values[card] = int(pair[1])
            card = None
    return idle,values


def wait_idle(group):
    for _ in range(30):
        if sample(group)[0]:
            return
        time.sleep(2)
    raise RuntimeError(group+" not idle")


def head_dir():
    if CLEAN and ROOT.name.endswith("-step200"):
        return ROOT / "head"
    return BUNDLE / "head"


def run_arm(run,group,job,arm,image):
    parent = run/job/arm
    parent.mkdir(parents=True)
    path = parent/group
    options = dict(night=True,job=job,arm=arm,revision=REV,client=BUNDLE/"client",
                   input=BUNDLE/"input",mtp3=BUNDLE/"mtp3",frozen=run/"frozen-article-requests.jsonl" if job!="A" else None)
    if CLEAN:
        options["clean_rev"] = REV
    if job != "A":
        options["jit"] = run / "jit" / f"{group}-{arm}"
    peak = {}
    failures = []
    try:
        wait_idle(group)
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(node.group,group,head_dir(),image,None,parent,articles=options)
            while not task.done():
                try:
                    for card,val in sample(group)[1].items():
                        peak[card] = max(peak.get(card,0),val)
                except Exception as exc:
                    print("HBM sample",type(exc).__name__,flush=True)
                time.sleep(3)
            require(task.result()==0,"worker failed")
    except Exception as exc:
        failures.append(type(exc).__name__)
        traceback.print_exc()
    finally:
        if (path/"launch.json").exists():
            argv = read(path/"launch.json")["argv"]
            name = argv[argv.index("--name")+1]
            container = node.initial.command("docker","ps","-q","--filter","label=qwen38.deepspec.run="+str(path),
                                             "--filter","name=^/"+name+"$")
            if container:
                subprocess.run(["docker","stop","-t","60",container],check=True)
        wait_idle(group)
    result = read(path/"summary.json") if (path/"summary.json").exists() else {}
    result.update(peak_hbm_mib=peak,peak_hbm_gib=round(max(peak.values())/1024,2) if peak else None)
    if (path/"http.jsonl").exists() and "completed" not in result:
        records = lines(path/"http.jsonl")
        result.update(requests=len(records),completed=sum(row["code"]==200 for row in records),
                      errors=sum(row["code"]!=200 for row in records))
    if job=="A":
        summaries = client.outcomes(path)
        result["valid_articles"] = sum(client.valid(v) for v in summaries.values())
    if job != "A":
        result.update(namespace=f"article-{job}-{arm}", warmup_namespace=f"warmup-{job}",
                      ignore_eos_requested=True, ignore_eos_for_tools=False)
    if len(peak)!=4:
        failures.append("Incomplete HBM samples")
    result.update(status="FAIL" if failures else "PASS",reason=failures)
    save(parent/"result.json",result)
    return result


def paired(run,group,job,image):
    values = {}
    for arm in ARMS:
        try:
            values[arm] = run_arm(run,group,job,arm,image)
        except Exception as exc:
            traceback.print_exc()
            values[arm] = dict(status="FAIL",reason=[str(exc)])
    results = dict(group=group,job=job,arms=values,status="FAIL")
    if job == "A" and values["mtp3"]["status"]=="PASS":
        baseline = lines(run/job/"mtp3"/group/"http.jsonl")
        write_lines(run/"frozen-article-requests.jsonl",
                    [dict(body=r["body"],completion_tokens=len(r["ids"])) for r in baseline])
    if all(v["status"]=="PASS" for v in values.values()):
        a,b = [lines(run/job/arm/group/"http.jsonl") for arm in ARMS]
        results["token_delta"] = values["orthrus"]["tokens"]-values["mtp3"]["tokens"]
        results["length_differences"] = abs(len(a)-len(b))+sum(len(x["ids"])!=len(y["ids"]) for x,y in zip(a,b))
        results["token_matches"] = sum(x["ids"]==y["ids"] for x,y in zip(a,b))
        if job=="A":
            left,right = [client.outcomes(run/job/arm/group) for arm in ARMS]
            require(left.keys()==right.keys()==read(BUNDLE/"inputs.json").keys(),"Article IDs differ")
            results["equal_articles"] = sum(left[k]["analysis"]==right[k]["analysis"] for k in left)
            results["equal_text"] = sum(x["text"]==y["text"] for x,y in zip(a,b))
            def parsed(row):
                return [(f["name"],json.loads(f["arguments"])) for f in row["functions"]]
            results["equal_json"] = sum(parsed(x)==parsed(y) for x,y in zip(a,b) if x["functions"] or y["functions"])
            results["json_pairs"] = sum(bool(x["functions"] or y["functions"]) for x,y in zip(a,b))
            results["same_requests"] = len(a)==len(b) and all(x["body"]==y["body"] for x,y in zip(a,b))
            results["paired_requests"] = min(len(a),len(b))
            results["article_match_pct"] = 100*results["equal_articles"]/50
            results["text_match_pct"] = 100*results["equal_text"]/len(a) if results["same_requests"] else None
            results["json_match_pct"] = 100*results["equal_json"]/results["json_pairs"] if results["json_pairs"] and results["same_requests"] else None
            results["status"]="PASS"
        else:
            require([r["index"] for r in a] == [r["index"] for r in b] == list(range(COUNT)),
                    "Replay index mismatch")
            require([r["limit"] for r in a] == [r["limit"] for r in b], "Replay limits differ")
            results.update(replay_verdict(values))
            results["gain_pct"]=100*(values["orthrus"]["tok_s"]/values["mtp3"]["tok_s"]-1)
    if job!="A" and "token_delta_pct" in results:
        results["exact_len_match"] = {name: value["exact_len_match"] for name, value in values.items()}
    if job=="A":
        results["valid_articles"] = {k:v.get("valid_articles",0) for k,v in values.items()}
    if results["status"]=="FAIL" and "reason" not in results:
        results["reason"] = {k:v.get("reason") for k,v in values.items() if v["status"]=="FAIL"}
    save(run/job/"pair.json",results)
    return results


def report(run):
    results = [read(p) for p in sorted(run.glob("*/pair.json"))]
    out = ["# Article summary · "+REV[:7],"","| Job | Cards | Arm | Status | OK / errors | Tokens | tok/s | Gain % | TTFT avg/p50/p95 ms | TPOT avg/p50/p95 ms | Accept | Prefix % | HBM GiB | Fallback / mismatches | Exact / 220 | Non-exact | token_delta_pct (ratio) |",
           "|---" * 17 + "|"]
    for pair in results:
        for name,arm in pair["arms"].items():
            vals=[pair["job"],pair["group"],name,pair["status"],"%s / %s"%(arm.get("completed","—"),arm.get("errors","—")),arm.get("tokens"),
                  arm.get("tok_s"),pair.get("gain_pct") if name=="orthrus" else None,arm.get("ttft_ms"),arm.get("tpot_ms"),arm.get("accepted"),
                  arm.get("prefix_pct"),arm.get("peak_hbm_gib"),arm.get("failures")]
            if pair["job"] != "A":
                vals.extend([arm.get("exact_len_match"), arm.get("length_diff"),
                             str(pair["token_delta_pct"]) if "token_delta_pct" in pair else None])
            else:
                vals.extend([None, None, None])
            out.append("| "+" | ".join("—" if v is None else "%.2f"%v if isinstance(v,float) else str(v) for v in vals)+" |")
    for pair in results:
        out.append("\n"+pair["job"]+" "+pair["status"]+" "+json.dumps({k:v for k,v in pair.items() if k not in ("job","arms","status","group")}))
    (run/"summary.md").write_text("\n".join(out)+"\n")
    (run/"summary.json").write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n")


def stage(run):
    node.HERE = ROOT/"eval"
    node.MODEL = BUNDLE/"model"
    node.BLUEPRINT = BUNDLE/"blueprint"
    node.CANDIDATE = run/"candidate"
    shutil.copytree(ROOT/"source",node.CANDIDATE)
    compatibility = {}
    if CLEAN:
        compatibility = clean_v2.prepare(node.CANDIDATE, head_dir())
    else:
        importlib.import_module("ultimate-compat").apply(node.CANDIDATE)
        subprocess.run([sys.executable,"-B",str(node.HERE/"agentx-scheduler-metrics.py"),str(node.CANDIDATE)],
                       env=dict(os.environ,AGENTX_SEALED="1"),check=True)
    data = read(BUNDLE/"bundle.json")
    require((ROOT/"revision.txt").read_text().strip()==REV, "Candidate revision")
    require(all((BUNDLE/"model"/name).is_file() and not (BUNDLE/"model"/name).is_symlink()
                for name in read(BUNDLE/"modelscope-shards.json")["shards"]), "Model shards not linked")
    require(data["mtp3"]==node.initial.MTP3, "MTP3 revision")
    head = head_dir()
    require(node.plan.sha256(BUNDLE/"bundle.json")==read(BUNDLE/"verified.json")["bundle"],"Bundle identity")
    for name,digest in data["files"].items():
        if name.startswith(("input/","mtp3/","client/")) or (name.startswith("head/") and head == BUNDLE/"head"):
            require(node.plan.sha256(BUNDLE/name)==digest,"Invalid "+name)
    require(len(read(BUNDLE/"inputs.json"))==50,"Article count")
    if head == BUNDLE / "head":
        meta = read(head / "conversion.json")
        require(meta["training_step"] == 500, "Step 500 identity")
    else:
        meta = node.verify_head(head, read(head / "tp4.json"), 200)
    save(run/"identity.json",dict(orthrus=REV,mtp3=data["mtp3"],image=data["image"],
        step=meta["training_step"], head=str(head), rank_sha256=meta["rank_sha256"],
        input_rank_sha256=meta["input_rank_sha256"],
        compatibility=compatibility, sources={p.name:node.plan.sha256(p) for p in node.HERE.glob("*.py")}))
    return data["image"]


def replay_directory():
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target = ROOT / ("replay-v2-" + stamp)
    # The campaign lock serializes creation, including retries in the same second.
    suffix = 1
    while target.exists():
        suffix += 1
        target = ROOT / f"replay-v2-{stamp}-{suffix:02d}"
    target.mkdir(mode=0o700)
    return target


def main(replay_only=False, orthrus_rev=None, steps=None):
    global REV, CLEAN, ROOT
    if orthrus_rev is not None:
        require(replay_only, "clean-v2 only supports replay")
        REV = clean_v2.revision(orthrus_rev)
        CLEAN = True
        require((ROOT/"revision.txt").read_text().strip() == REV, "Candidate revision mismatch")
    require(node.initial.command("hostname","-s")=="node8","node8 only")
    os.environ.update(CORE_PR27="1",CORE_PR28="1",CORE_MTP_BACKEND="pypto")
    with (BUNDLE/".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if CLEAN else fcntl.LOCK_EX|fcntl.LOCK_NB)
        if steps is None:
            return run_locked(replay_only)[1]
        require(CLEAN and steps in ((200,), (500,), (500, 200)), "Expected 200, 500 or 500,200")
        first = None
        failed = 0
        for step in steps:
            ROOT = BUNDLE / f"tools-clean-v2-{REV}-step{step}"
            require((ROOT / "revision.txt").read_text().strip() == REV, "Candidate revision mismatch")
            print("Step", step, ROOT, flush=True)
            run, status = run_locked(True, first)
            failed |= status
            if first is None:
                first = run
        return failed


def run_locked(replay_only, frozen_from=None):
    check_ports()
    node.initial.idle()
    run = replay_directory() if replay_only else Path(tempfile.mkdtemp(prefix="night-", dir=ROOT))
    pointer = "latest-replay-v2.txt" if replay_only else "latest.txt"
    (ROOT / pointer).write_text(str(run) + "\n")
    if replay_only:
        print("Replay", run.name, flush=True)
        if frozen_from is None:
            anchor_root = BUNDLE / "tools-3f8396f" if CLEAN else ROOT
            anchor = Path((anchor_root / "latest.txt").read_text().strip())
            if CLEAN:
                require(anchor.resolve().parent == anchor_root.resolve(), "Unexpected Stage A path")
            freeze_anchor(anchor, run)
        else:
            receipt = read(frozen_from / "anchor.json")
            for name in ("anchor.json", "frozen-article-requests.jsonl"):
                shutil.copyfile(frozen_from / name, run / name)
            require(node.plan.sha256(run / "frozen-article-requests.jsonl") == receipt["frozen_sha256"],
                    "Frozen Stage A requests changed")
    image = stage(run)
    try:
        try:
            if not replay_only:
                paired(run,"0123","A",image)
        except Exception as exc:
            traceback.print_exc()
            save(run/"A/pair.json",dict(job="A",group="0123",status="FAIL",arms={},reason=str(exc)))
        if not (run/"frozen-article-requests.jsonl").exists():
            print("No valid MTP3 anchor, replay skipped",flush=True)
            return run, 1
        def schedule(group):
            for c in GROUPS[group]:
                job = "C"+str(c)
                try:
                    paired(run,group,job,image)
                except Exception as exc:
                    traceback.print_exc()
                    save(run/job/"pair.json",dict(job=job,group=group,status="FAIL",arms={},reason=str(exc)))
        with ThreadPoolExecutor(max_workers=2) as pool:
            for task in as_completed([pool.submit(schedule,g) for g in GROUPS]):
                task.result()
    finally:
        report(run)
    node.initial.idle()
    print("Summary",run/"summary.md",flush=True)
    return run, int(any(x["status"] not in ("PASS", "passed", "review") for x in read(run/"summary.json")))

def status():
    pointer = ROOT / "latest-replay-v2.txt"
    if not pointer.exists():
        pointer = ROOT / "latest.txt"
    if not pointer.exists():
        print("Preparing")
        return
    run = Path(pointer.read_text().strip())
    print(run, "summary" if (run/"summary.md").exists() else "running or interrupted")
    for job in ("A","C1","C4","C8","C16","C32"):
        path = run/job
        if (path/"pair.json").exists():
            pair = read(path/"pair.json")
            arms = pair["arms"]
            if job=="A":
                print("A valid articles",pair.get("valid_articles"),"equal",pair.get("equal_articles","—"),
                      "text/json %",pair.get("text_match_pct","—"),pair.get("json_match_pct","—"))
            print(job,pair["status"]," ".join("%s %.2f tok/s %s/%s acc=%s"%(k,v.get("tok_s",0),
                  v.get("completed",0),v.get("requests",0),round(v["accepted"],2) if v.get("accepted") is not None else "—")
                  for k,v in arms.items()),"Δtok",pair.get("token_delta","—"),
                  "delta", pair.get("token_delta_pct", "—"),
                  "gain", "%.2f%%"%pair["gain_pct"] if "gain_pct" in pair else "—",
                  "equal articles",pair.get("equal_articles","—") if job=="A" else "—")
        elif path.exists():
            for log in sorted(path.glob("*/*/driver.log")):
                print(job, log.parent.parent.name, "started")


if __name__=="__main__":
    if sys.argv[1:] == ["status"]:
        status()
    elif len(sys.argv)==2 and sys.argv[1] in GROUPS:
        worker(sys.argv[1])
    elif len(sys.argv) == 6 and sys.argv[1:3] == ["replay", "--orthrus-rev"] and sys.argv[4] == "--steps":
        sys.exit(main(True, sys.argv[3], tuple(map(int, sys.argv[5].split(",")))))
    elif len(sys.argv) == 4 and sys.argv[1:3] == ["replay", "--orthrus-rev"]:
        sys.exit(main(replay_only=True, orthrus_rev=sys.argv[3]))
    elif sys.argv[1:] == ["replay"]:
        sys.exit(main(replay_only=True))
    elif not sys.argv[1:]:
        sys.exit(main())
    else:
        raise SystemExit("Expected replay or status")
