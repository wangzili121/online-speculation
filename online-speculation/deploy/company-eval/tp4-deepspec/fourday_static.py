"""Fixed-length, paired TP4 cohorts. Only aggregate numeric results are published."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess as sp
import time
from urllib.request import build_opener, ProxyHandler, Request

import pace_pair as p

D = p.ROOT
LEGACY = p.W / "results/eval-step200-v3-c64/static"
FIX = D / "fixtures"
SHORT = ("humaneval", "gsm8k", "math500", "arena-hard-v2")
LONG = ("longswe-32k", "longswe-64k")
MISSING = ("throughput_100k-low_entropy", "longswe-128k")
SCAN = (1, 4, 8, 12, 16, 20, 24, 32, 48, 64)
MODEL = "Qwen3.8-27B-PyPTO"


def reference(name):
    prior = p.W / "results/eval-step200-v3-20261228/night/lengths" / (name+".json")
    source = p.W / "ultimate-fixtures" / ("speed.json" if name.startswith("throughput") else "longswe.json")
    old = {item["id"]:item["tokens"] for item in p.read(source)["rows"][name]}
    limits = {}
    for ident, length, limit in p.read(prior)["rows"]:
        p.require(ident not in limits and len(old[ident]) == length and limit > 0, "AR reference mismatch")
        limits[ident] = limit
    return old, limits


def prepare(*, strict=False):
    FIX.mkdir(exist_ok=True)
    lengths = D / "lengths"
    if strict:
        lengths.mkdir()
    ready = set()
    for suite, names in (("deepspec", SHORT), ("longswe", LONG + MISSING[1:]), ("speed", MISSING[:1])):
        try:
            rows = p.read(LEGACY / "fixtures" / (suite+".json"))
        except (OSError, ValueError) as exc:
            if strict:
                raise
            print("fixture unavailable", suite, type(exc).__name__, flush=True)
            continue
        if strict:
            p.require(set(names) <= rows.keys(), "missing " + suite + " fixture")
            names = sorted(set(rows) - {"aime25"})
        for name in names:
            try:
                data = rows[name]
                p.require(len(data) >= 64 and len({x["id"] for x in data}) == len(data), name)
                if strict:
                    context = 4096 if suite == "deepspec" else 262144
                    cap = 4096 if suite == "longswe" else 2048
                    p.require(all(isinstance(row["tokens"], list) and 0 < len(row["tokens"]) <= context-cap
                                  for row in data), "invalid prompt length " + name)
                if name not in MISSING:
                    vector = LEGACY / "lengths" / (name+".json")
                    frozen = p.read(vector)["rows"]
                    p.require(len(frozen) == len(data), "length count")
                    for item, (ident, length, limit) in zip(data, frozen):
                        p.require(item["id"] == ident and len(item["tokens"]) == length and limit > 0,
                                  "frozen prompt mismatch")
                        if strict:
                            p.require(type(limit) is int and limit <= cap, "invalid limit " + name)
                        item["limit"] = limit
                    if strict:
                        shutil.copyfile(vector, lengths / vector.name)
                elif strict:
                    old, limits = reference(name)
                    reuse = [[row["id"], len(row["tokens"]), limits[row["id"]]] for row in data
                             if row["id"] in limits and old[row["id"]] == row["tokens"]]
                    p.save(lengths / (name+"-reuse.json"), {"rows": reuse, "pending_ar": len(data)-len(reuse)})
                    print(name, "pending AR", len(data)-len(reuse), flush=True)
                p.save(FIX / (name+".json"), data)
                ready.add(name)
            except (OSError, KeyError, ValueError) as exc:
                if strict:
                    raise
                print("fixture failed", name, type(exc).__name__, flush=True)
    if strict:
        p.require(set(SHORT + LONG + MISSING) <= ready, "incomplete fixtures")
        p.require({f.stem for f in (LEGACY/"lengths").glob("*.json")} <= ready, "unmatched length file")
    transfer()
    return len(ready)


def transfer():
    names = [str(f.relative_to(D)) for f in FIX.glob("*.json")]
    names.extend(str(f.relative_to(D)) for f in (D/"lengths").glob("*.json"))
    if not names:
        return
    (FIX/"SHA256SUMS").write_text("".join(f"{p.sha(D/f)}  {f}\n" for f in sorted(names)))
    p.copy_tree(D, [*names, "fixtures/SHA256SUMS"])
    p.remote("cd", str(D), "&& sha256sum -c --quiet fixtures/SHA256SUMS")


def probe_vllm():
    images = [p.CLIENT]
    try:
        for line in p.out("docker", "images", "--no-trunc", "--format", "{{.Repository}} {{.ID}}").splitlines():
            name, image = line.split()
            if "vllm" in name.lower() and image not in images:
                images.append(image)
        for image in images:
            try:
                result = p.out("docker", "run", "--rm", "--runtime=runc", "--network=none", "--pull=never", "--entrypoint",
                               "python", image, "-c", "import vllm,vllm_ascend; print(vllm.__version__)", timeout=100)
                print("vLLM-Ascend", image, result.splitlines()[-1])
                return image
            except (OSError, sp.SubprocessError, ValueError):
                continue
    except (OSError, sp.SubprocessError, ValueError):
        pass
    print("vLLM-Ascend SKIP: no usable local image", flush=True)
    return None


def vllm_args(case, placement, model, mode):
    image = probe_vllm()
    if not image:
        return None
    args = ["docker", "run", "--rm", "--init", "--pull=never", "--runtime=runc", "--network=host",
            "--name", "vllm-"+case.name, "--label", "qwen38.deepspec.run="+str(case),
            "--shm-size=96g", "--cpuset-cpus", placement["cpus"], "--cpuset-mems", placement["mems"],
            "-v", str(model)+":/models/qwen:ro", "-v", str(case)+":/case:rw"]
    for dev in ["davinci_manager","devmm_svm","hisi_hdc"] + ["davinci"+x for x in placement["cards"]]:
        args += ["--device", "/dev/"+dev]
    paths = {"/usr/local/Ascend/driver", "/usr/local/dcmi", "/etc/ascend_install.info",
             "/etc/hccn.conf", "/etc/vnpu.cfg"}
    paths.update(str(q.resolve().parent) for q in model.iterdir() if q.is_symlink())
    for path in sorted(paths):
        if Path(path).exists():
            args += ["-v", path+":"+path+":ro"]
    for setting in ("VLLM_WORKER_MULTIPROC_METHOD=spawn", "VLLM_USE_V2_MODEL_RUNNER=0",
                    "HCCL_BUFFSIZE=200", "HCCL_SOCKET_FAMILY=AF_INET", "OMP_NUM_THREADS=4",
                    "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1",
                    "ASCEND_RT_VISIBLE_DEVICES="+",".join(placement["cards"])):
        args += ["-e", setting]
    args += ["--entrypoint", "bash", image, "-lc",
             'export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/dcmi:${LD_LIBRARY_PATH:-}; exec python -u -m vllm.entrypoints.openai.api_server "$@"',
             "_", "--host", "127.0.0.1", "--port", "19070", "--model", "/models/qwen",
             "--served-model-name", MODEL, "--tensor-parallel-size", "4", "--dtype", "bfloat16",
             "--max-model-len", "4096" if mode=="short" else "262144",
             "--max-num-seqs", "32", "--max-num-batched-tokens", "2048" if mode=="short" else "4096",
             "--gpu-memory-utilization", "0.92", "--enable-chunked-prefill", "--block-size", "128",
             "--speculative-config", '{"method":"mtp","num_speculative_tokens":3}',
             "--limit-mm-per-prompt", '{"image":0,"video":0}', "--generation-config", "vllm",
             "--no-enable-prefix-caching" if mode=="short" else "--enable-prefix-caching"]
    return args


def wait_vllm(proc):
    deadline = time.monotonic()+2100
    while time.monotonic()<deadline and proc.poll() is None:
        try:
            if p.eval_runtime.get(p.URL+"/v1/models")["data"][0]["id"] == MODEL:
                return
        except (OSError, ValueError):
            pass
        time.sleep(5)
    raise TimeoutError("vLLM startup")


def request(row, temperature, namespace, seed, vllm=False, ar=False):
    limit = row["limit"]
    args = dict(model=MODEL, prompt=row["tokens"], temperature=temperature,
                top_p=0.95 if temperature else 1.0, seed=seed, max_tokens=limit,
                ignore_eos=not ar, stream=True, stream_options={"include_usage":True})
    if vllm:
        args["return_token_ids"] = True
        args["cache_salt"] = namespace
    req = Request(p.URL+"/v1/completions", json.dumps(args).encode(),
                  {"Content-Type":"application/json", "x-pypto-cache-namespace":namespace})
    start = time.monotonic()
    first = last = usage = None
    done = False
    ids = []
    fragments = []
    with build_opener(ProxyHandler({})).open(req, timeout=14400) as res:
        for line in res:
            if not line.startswith(b"data:"):
                continue
            body = line[5:].strip()
            if body == b"[DONE]":
                done = True
                break
            msg = json.loads(body)
            p.require("error" not in msg, "stream error")
            usage = msg.get("usage") or usage
            for choice in msg.get("choices", []):
                chunk = choice.get("token_ids") or []
                text = choice.get("text") or ""
                if chunk or text:
                    ids.extend(chunk)
                    fragments.append(text)
                    last = time.monotonic()
                    first = first or last
    p.require(done and usage and first and usage["prompt_tokens"] == len(row["tokens"]), "invalid SSE")
    n = usage["completion_tokens"]
    p.require(0 < n <= limit and (ar or n == limit), "output length mismatch")
    output = json.dumps(ids) if ids else "".join(fragments)
    return dict(n=n, ttft=(first-start)*1000, tpot=(last-first)*1000/max(n-1,1),
                digest=hashlib.sha256(output.encode("utf-8")).hexdigest())


def cohort(rows, c, temp, namespace, vllm=False):
    pending = deque(enumerate(rows))
    results = [None]*len(rows)
    def worker():
        while True:
            try:
                i, item = pending.popleft()
            except IndexError:
                return
            results[i] = request(item, temp, namespace, 20260707+i, vllm)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=c) as pool:
        list(pool.map(lambda _: worker(), range(c)))
    elapsed = time.monotonic() - start
    return results, sum(x["n"] for x in results)/elapsed


def probe_sampling(vllm):
    tokens = [1000+i for i in range(64)]
    row = dict(tokens=tokens, limit=32)
    samples = [request(row, 1.0, "sampling-proof-"+str(i), i, vllm)["digest"] for i in range(3)]
    p.require(all(samples) and len(set(samples)) > 1, "temperature appears inactive")


def freeze(case):
    for name in MISSING:
        try:
            rows = p.read(FIX/(name+".json"))
            try:
                old, limits = reference(name)
            except (OSError, KeyError, ValueError):
                old, limits = {}, {}
            cap = 2048 if name.startswith("throughput") else 4096
            fresh = 0
            for i,row in enumerate(rows):
                ident = row["id"]
                if ident in limits and old.get(ident)==row["tokens"]:
                    row["limit"] = limits[ident]
                else:
                    row["limit"] = cap
                    row["limit"] = request(row,0,"ar-"+name,20260707+i,ar=True)["n"]
                    fresh += 1
                p.require(0 < row["limit"] <= cap, "bad limit")
            p.save(FIX/(name+"-frozen.json"),rows)
            print(name, "AR new", fresh, flush=True)
        except Exception as exc:
            print(name,"AR failed",type(exc).__name__, flush=True)


def points(kind, profile):
    if kind=="missing":
        return [(n,64,0) for n in MISSING]
    if kind=="scan":
        names = (SHORT[0],SHORT[1],SHORT[3]) if profile=="short" else LONG[:1]
        return [(n,c,0) for n in names for c in SCAN]
    names = SHORT if profile=="short" else LONG
    conc = (1,4,8,16,32) if profile=="short" else (1,4,8)
    return [(n,c,t) for n in names for c in conc for t in (0,0.6,1.0)]


def measure(case, name, c, temp, kind, vllm):
    label = f"{name}-c{c}-t{temp}"
    dest = case/label
    dest.mkdir()
    fixture = FIX/(name+("-frozen" if kind=="missing" else "")+".json")
    rows = p.read(fixture)
    p.require(len(rows) >= c and all(x["limit"] > 0 for x in rows), "fixture incomplete")
    rng = random.Random(label)
    warm = [dict(tokens=[rng.randrange(1000,12000) for _ in item["tokens"]],
                 limit=min(32,item["limit"]) if "longswe" in name or "throughput" in name else item["limit"])
            for item in rows[:c]]
    cohort(warm,c,temp,"warm-"+label,vllm)
    def metrics():
        return {} if vllm else p.eval_runtime.get(p.URL+"/metrics")
    before = metrics()
    data, rate = cohort(rows,c,temp,"formal-"+label,vllm)
    after = metrics()
    if not vllm:
        p.require(after["requests"]["completed"]-before["requests"]["completed"] == len(rows), "completion count")
        for k in ("errors","cancelled"):
            p.require(after["requests"][k]==before["requests"][k],k)
        if not after["prefix_cache_enabled"]:
            p.require(after["tp4"]["cache"]["prefix_cache_hits_tokens"] == 0, "short prefix hit")
    def quantiles(key):
        xs=sorted(r[key] for r in data)
        return [round(xs[math.ceil(len(xs)*q)-1],2) for q in (.5,.95)]
    out=dict(dataset=name,c=c,temperature=temp,top_p=0.95 if temp else 1.0,
             fixture=p.sha(fixture),tok_s=rate,requests=len(data),tokens=sum(x["n"] for x in data),
             ttft_ms=quantiles("ttft"),tpot_ms=quantiles("tpot"),
             first_ttft_ms=sum(x["ttft"] for x in data[:c])/c,
             rest_ttft_ms=sum(x["ttft"] for x in data[c:])/max(1,len(data)-c))
    if temp:
        baseline=p.read(case/f"{name}-c{c}-t0/result.json")
        out["retained_pct"]=100*rate/baseline["tok_s"]
    p.save(dest/"result.json",out)
    print(label,round(rate,2),flush=True)


def run(job, case):
    kind, arm, profile = job.split("-")
    if kind=="freeze":
        freeze(case)
        return
    vllm = arm=="vllm"
    sampling_ok = None
    failures = []
    for name,c,temp in points(kind,profile):
        try:
            if temp and sampling_ok is None:
                sampling_ok = False
                probe_sampling(vllm)
                sampling_ok = True
            p.require(not temp or sampling_ok, "sampling not verified")
            measure(case,name,c,temp,kind,vllm)
        except Exception as exc:
            failures.append([name,c,temp,type(exc).__name__])
            print(name,c,temp,"failed",type(exc).__name__,flush=True)
    p.save(case/"summary.json",dict(errors=failures,completed=len(list(case.glob("*/result.json")))))
    p.require(not failures, "incomplete static cohort")
