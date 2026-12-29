"""Resume the isolated Step 200 hot retake and the remaining S4 measurements."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

W = Path("/workspace/models/wangzili/orthrus-eval-work")
R = W/"results/eval-step200-v3-20261228"
B = R/"night"
PARENT = R/"retakes"
E = W/"relay-v3-8e516b69/tp4-deepspec"
FIX = E.parent/"s4-fix/tp4-deepspec"
O = "8e516b695541a6b925a75abc7d75998eda8b4824"
M = "27b5d34e7ba4cc5dcc472c8e8fd0e436c82d43bf"
arms = ("mtp3","orthrus")
groups = ("0123","4567")
def read(p): return json.loads(p.read_bytes())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def out(*args): return subprocess.check_output(args,text=True,timeout=30).strip()
def spike(d):
    a,b = d["first_batch_ttft_ms_mean"],d["remaining_ttft_ms_mean"]
    return b is not None and a>=3*b and a-b>=1000

def preflight(*, c64=False):
    global m, plan, progress, night, n, saved, original, chosen
    need(os.uname().nodename.split(".")[0]=="node7","主机或目录不符")
    need(Path((R/"night-path.txt").read_text().strip()).resolve()==E,"评测入口不符")
    pins = (
        (E/"night.py","57fe13a30abc7c0433e2912bc98b58eb28acf263e28e2795574462fca33f873e"),
        (E/"night_client.py","7bed2618a6e8e51d5dc3f52b96eb358660ec8eaa01325d4005d44398a3fbdedf"),
        (E/"bench.py","dc2b08142ae377278a7a0230e8ce7238abe443035507a2915df0ef0a676fb7f1"),
        (E/"relay.py","adbc69ea7ec9e1d6cfa217c2250afdd9cd6056139362b1fd9bcdcd0f7b5904b9"),
        (FIX/"night.py","eab13c2f5fbf6a5e0ed9f82265e5ec66f9bece971dab5fa9ab1fecf016e33407"),
        (FIX/"s4_repair.py","a0da4d32aae364f4279e7ef68f5247e600c6adafeaf1cc285149ff080eb8afe8"))
    for p,h in (pins[:3] if c64 else pins):
        need(sha(p)==h,"评测脚本不符 "+p.name)
    m,plan,progress = map(read,(R/"manifest.json",B/"matrix.json",R/"progress.json"))
    need((m["orthrus"],m["mtp3"],m["head"]["training_step"])==(O,M,200),"版本不符")
    states = {(x["phase"],x["stage"]):x["status"] for x in progress["results"]}
    need(c64 or progress["phase"] in ("remaining","complete") and all(states.get(key)=="passed" for key in
         (("quick",3),("agentx",2),("remaining",3))),"S2/S3 未通过")
    os.environ.update(NIGHT_CLEAN_REV=O,NIGHT_RUN_TAG="v3",NIGHT_STEP="200",NIGHT_RESULTS_DIR=str(R),
                      NIGHT_HEAD_DIR=m["head"]["path"],NIGHT_SUPPLEMENT="0",CORE_MTP_BACKEND="pypto",
                      CORE_PR27="1",CORE_PR28="1",GIT_TERMINAL_PROMPT="0",GIT_OPTIONAL_LOCKS="0")
    os.environ.pop("NIGHT_PHASE",None)
    sys.path.insert(0,str(E))
    import night
    night.configure("v3",200,R)
    need(json.loads(json.dumps(night.PLAN))==plan and night.greedy_passed(),"矩阵或 S0 不符")
    n = night.n
    info = read(R/"service-identity.json")
    need(info["source"]==O and info["image"]==m["head"]["image_id"] and
         out("docker","image","inspect","--format","{{.Id}}",info["image"])==info["image"],"镜像不符")
    need(n.verify_head(Path(info["head"]),m["head"],200)==read(R/"head-conversion.json"),"权重不符")
    need(all(sha(n.CANDIDATE/k)==v for k,v in info["files"].items()),"Orthrus 源码不符")
    need((n.STATE/("serving-"+M)).is_dir(),"缺少本地 MTP3 源码")
    saved = {R/"phase1"/g/"greedy.json":sha(R/"phase1"/g/"greedy.json") for g in groups}
    if c64:
        return
    original,chosen = {},[]
    for x in plan["windows"]+plan["static"]:
        name,g = x["name"],x["group"]
        pair = []
        for arm in arms:
            p = B/g/"done"/arm/(name+".json")
            d = read(p)
            need((d["revision"],d["arm"],d["group"],d["training_step"])==(m[arm],arm,g,200) and d["tok_s"]>0,"身份异常 "+name)
            saved[p] = sha(p)
            pair.append(d)
        if name.startswith("agentx-"):
            need(all(d["valid"] for d in pair),"AgentX 无效")
            continue
        ref = B/"lengths"/(x["dataset"]+".json")
        saved[ref] = sha(ref)
        need(all(d["lengths"]==saved[ref] and d["output_len_diff"]==0 for d in pair)
             and all(pair[0][k]==pair[1][k] for k in ("requests","output_tokens")),"负载异常 "+name)
        original[name] = pair
        if x["suite"]=="deepspec" and any(spike(d) for d in pair): chosen.append(x)
    need(len(original)==74 and len(plan["static"])==74 and [sum(x["group"]==g for x in chosen) for g in groups]==[8,10],"筛查结果已变化")
    need(all(x["profile"]["context"]==4096 and x["profile"]["prefix_entries"]==0 for x in chosen),"4K 配置不符")
    need({"gsm8k/c4","math500/c32","aime25/c16","alpaca/c32"}<={x["name"] for x in chosen},"必测点缺失")


def unchanged():
    need(all(sha(p)==h for p,h in saved.items()),"原始记录变化")
def idle():
    n.initial.idle()
    for g in groups:
        need(not out("docker","ps","-aq","--filter","label=newtpf.overnight="+str(B/g)),"原容器未释放")

def hot(T):
    A = T/"night"
    night.BASE = A
    for g in groups: (A/g).mkdir(parents=True,exist_ok=True)
    (A/"lengths").mkdir(exist_ok=True)
    fixture = n.fixture("deepspec",A)
    data,digest = read(fixture),sha(fixture)
    fixtures = {"deepspec":(data,digest)}
    synthetic = {}
    for x in chosen:
        name,ds = x["name"],x["dataset"]
        src = B/"lengths"/(ds+".json")
        dest = A/"lengths"/src.name
        if not dest.exists(): shutil.copyfile(src,dest)
        v = read(dest)
        need(sha(dest)==saved[src] and night.valid_lengths(v,data,digest,ds),"冻结长度异常 "+name)
        rng = random.Random("s3-hot-v1/"+name)
        rows = []
        for i,(real,ref) in enumerate(zip(data["rows"][ds],v["rows"])):
            tokens = [rng.randrange(1000,12000) for _ in range(ref[1])]
            need(tokens!=real["tokens"],"合成输入冲突")
            rows.append(dict(id="warm-"+str(i),tokens=tokens,fixed_output_tokens=ref[2]))
        synthetic[name] = rows
    receipt = dict(source=str(R),orthrus=O,mtp3=M,step=200,points=chosen,
        flags={k:[a for a,d in zip(arms,v) if spike(d)] for k,v in original.items() if any(spike(d) for d in v)},
        source_sha256={str(p.relative_to(R)):h for p,h in saved.items()},
        synthetic_sha256={k:hashlib.sha256(json.dumps(v).encode()).hexdigest() for k,v in synthetic.items()})
    if (T/"manifest.json").exists():
        need(read(T/"manifest.json")==receipt,"复测清单不符")
    else:
        night.save(T/"manifest.json",receipt)
    def lane(g):
        points = [x for x in chosen if x["group"]==g]
        with night.reserve(g):
            for arm in arms:
                pending = [x for x in points if not night.paired(g,x)[arms.index(arm)].exists()]
                if not pending:
                    continue
                cache = "jit-short-"+("mtp3" if arm=="mtp3" else "orth")
                src = B/g/cache
                if src.is_dir() and not src.is_symlink() and not (A/g/cache).exists():
                    shutil.copytree(src,A/g/cache,copy_function=shutil.copyfile,
                        ignore=lambda p,names:[k for k in names if (Path(p)/k).is_symlink()])
                server = Path(tempfile.mkdtemp(prefix=arm+"-short-",dir=A/g))
                proc = None
                try:
                    proc,container,url = night.boot(g,"short",arm,server)
                    cfg = read(server/"config.json")
                    need(cfg["max_model_len"]==4096 and not cfg["prefix_cache"],"4K 配置异常")
                    for x in pending:
                        name = x["name"]
                        warm = server/"synthetic"/name
                        ns = "static-warm-"+arm+"-"+uuid.uuid4().hex
                        night.save(warm/"case.json",dict(namespace=ns,rows=synthetic[name],arm=arm,url=url,
                            max_tokens=data["max_tokens"],eos=data["eos"],concurrency=x["concurrency"]))
                        with (warm/"client.log").open("w") as log:
                            subprocess.run(["docker","exec",container,"/opt/orthrus-runtime/bin/python","-B",
                                "/eval/night_client.py","static","/work/"+str(warm.relative_to(server))],
                                stdout=log,stderr=subprocess.STDOUT,timeout=1800,check=True)
                        a = read(warm/"output.json")["summary"]
                        old = original[name][arms.index(arm)]
                        need(a["namespace"]==ns and a["prefix_cache_hits_tokens"]==0 and
                             all(a[k]==old[k] for k in ("requests","output_tokens")),"预热异常 "+name)
                        (server/name).mkdir(parents=True)
                        d = night.run_static(g,arm,x,server,server/name,container,url,fixtures)
                        need(d["namespace"]!=ns and d["prefix_cache_hits_tokens"]==0 and d["tok_s"]>0 and
                             all(d[k]==old[k] for k in ("lengths","requests","output_tokens","output_len_diff")),"复测异常 "+name)
                        d.update(group=g,arm=arm,revision=m[arm],training_step=200,warmup_namespace=ns,folder=str(server/name))
                        night.save(A/g/"done"/arm/(name+".json"),d)
                        print("HOT",g,arm,name,flush=True)
                finally:
                    night.cleanup(g)
                    if proc is not None: proc.wait(timeout=30)
    with ThreadPoolExecutor(2) as pool: list(pool.map(lane,groups))
    idle()
    unchanged()
    rows = []
    for x in chosen:
        name,g = x["name"],x["group"]
        pair = [read(A/g/"done"/a/(name+".json")) for a in arms]
        folders = [Path(d["folder"]) for d in pair]
        for arm,d,folder,old in zip(arms,pair,folders,original[name]):
            need(folder.resolve().is_relative_to(A/g) and folder.parts[-2:]==tuple(name.split("/")), "复测路径异常")
            need((d["arm"],d["group"],d["revision"],d["training_step"])==(arm,g,m[arm],200)
                 and d["tok_s"]>0 and d["prefix_cache_hits_tokens"]==0
                 and all(d[k]==old[k] for k in ("lengths","requests","output_tokens","output_len_diff")),
                 "复测记录不符 "+name)
            warm = read(folder.parent.parent/"synthetic"/name/"case.json")
            need(warm["rows"]==synthetic[name] and warm["concurrency"]==x["concurrency"]
                 and warm["namespace"]==d["warmup_namespace"]!=d["namespace"],"预热记录异常 "+name)
        cases = [read(p/"case.json") for p in folders]
        need(cases[0]["rows"]==cases[1]["rows"] and cases[0]["concurrency"]==cases[1]["concurrency"],"双臂请求不一致 "+name)
        bindings = []
        for p in folders:
            args = read(p.parent.parent/"launch.json")
            bindings.append((args[args.index("--cpuset-cpus")+1],[args[i+1] for i,v in enumerate(args) if v=="--device"]))
        need(bindings[0]==bindings[1],"绑卡不一致 "+name)
        gain = lambda v: round(100*(v[1]["tok_s"]/v[0]["tok_s"]-1),2)
        line = [name,g,gain(original[name]),gain(pair)]
        for d in pair:
            line.append([round(d["tok_s"],2),round(d["draft_accepted_per_round"],3),
                *[round(d[k+"_ms_"+q],1) for k in ("ttft","tpot") for q in ("mean","p50","p95")],
                round(d["first_batch_ttft_ms_mean"]/1000,2),
                round(d["remaining_ttft_ms_mean"]/1000,2) if d["remaining_ttft_ms_mean"] is not None else None,spike(d)])
        rows.append(line)
    result = dict(run=T.name,rev=O[:8],mtp=M[:7],step=200,count=len(rows),rows=rows)
    if (T/"summary.json").exists():
        need(read(T/"summary.json")==result,"复测汇总不符")
    else:
        night.save(T/"summary.json",result)
    print("HOT 18/18 核验通过，准备续跑 S4",flush=True)

def s4():
    night.BASE = B
    os.environ["NIGHT_PHASE"]="remaining"
    points = night.phase_points("fixed")
    need(len(points)==11 and len(plan["fixed"])==15,"S4 矩阵异常")
    def validate(x,arm,p):
        d=read(p)
        v=Path(d["directory"])/"validation.json"
        need((d["revision"],d["arm"],d["group"],d["training_step"])==(m[arm],arm,x["group"],200)
             and d["tok_s"]>0 and v.parent.name==x["name"] and read(v)["passed"],"S4 记录异常 "+x["name"])
        if not v.resolve().is_relative_to(B/x["group"]):
            rec=next((a for a in m["reused_mtp3"] if a["stage"]=="fixed" and a["name"]==x["name"]
                      and a["group"]==x["group"]),None)
            need(arm=="mtp3" and rec and sha(p)==rec["target_sha256"] and sha(v)==rec["validation_sha256"],"S4 基线异常")
    for x in plan["fixed"]:
        for arm,p in zip(arms,night.paired(x["group"],x)):
            if p.is_file(): validate(x,arm,p)
            else: need(x in points,"S4 快验缺失")
    night.save(R/"night.pid",os.getpid())
    night.record(4,"all","stage","running")
    def lane(g):
        for profile,arm,rows in night.batches(4,g):
            i = arms.index(arm)
            if all(night.paired(g,x)[i].is_file() for x in rows): continue
            state = night.step(4,g,profile+"-"+arm+"-s4",["unit","4",g,profile,arm],43200)
            need(state=="passed","S4 worker 未完成 "+g+" "+arm)
    with ThreadPoolExecutor(2) as pool: list(pool.map(lane,groups))
    for x in plan["fixed"]:
        for arm,p in zip(arms,night.paired(x["group"],x)): validate(x,arm,p)
    subprocess.run([sys.executable,"-B",str(FIX/"s4_repair.py")],check=True)
    result=read(R/"s4-repair/summary.json")["comparisons"]
    need(set(result)=={x["name"] for x in plan["fixed"]} and "inconclusive" not in result.values(),"S4 比较未完成")
    status="passed" if set(result.values())<={"passed","ttft_only_passed"} else "partial"
    for x in points: night.record(4,x["group"],"compare/"+x["name"],result[x["name"]])
    night.record(4,"all","stage",status)
    idle()
    unchanged()
    for g in groups: night.record(0,g,"release","passed")
    states=[x for x in progress["results"] if (x["phase"],x["stage"])!=("remaining",4)]
    states.append(dict(phase="remaining",stage=4,status=status))
    night.save(R/"progress.json",dict(phase="complete",results=states))
    (R/"final-summary.txt").write_text(night.overview()+"\n"+" ".join(f"{x['phase']}/S{x['stage']}={x['status']}" for x in states)+"\n")
    print("S4 15/15",status,"原始结果校验一致，8/8 空闲")

def runs():
    return sorted(p for p in PARENT.glob("s3-hot-*") if p.is_dir() and not p.is_symlink())


def status():
    active = []
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = p.read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if any(arg.startswith(os.fsencode(PARENT)+b"/s3-hot-") and arg.endswith(b"/run.py")
               for arg in args) or (b"run" in args or b"resume" in args) and any(
                   arg.endswith(b"/v3_hot.py") or arg==b"v3_hot.py" for arg in args):
            active.append(p.parent.name)
    print("复测接力 PID", ",".join(active) or "未见")
    available = runs()
    if not available:
        print("未找到复测目录")
        return
    root = available[-1]
    print("复测目录", root)
    for group in groups:
        slots = [{p.relative_to(root/"night"/group/"done"/arm)
                  for p in (root/"night"/group/"done"/arm).glob("*/*.json")} for arm in arms]
        print(group,"MTP3",len(slots[0]),"Orthrus",len(slots[1]),"配对",len(slots[0]&slots[1]))
    if (root/"summary.json").is_file():
        print((root/"summary.json").read_text().strip())
    elif (root/"driver.log").is_file():
        with (root/"driver.log").open("rb") as f:
            f.seek(max(0,f.seek(0,2)-4096))
            lines = f.read().decode(errors="replace").splitlines()
        if lines and lines[-1].startswith(("HOT ", "RuntimeError:", "FileNotFoundError:",
                                            "BlockingIOError:", "AssertionError:", "SystemExit:")):
            print("最近状态", lines[-1][:180])
    plan = read(B/"matrix.json")
    count = sum(all((B/x["group"]/"done"/arm/(x["name"]+".json")).is_file() for arm in arms)
                for x in plan["fixed"])
    print("S4 配对",count,"/15",read(R/"progress.json")["phase"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["run","resume","status"])
    args = parser.parse_args()
    if args.action=="status":
        status()
        return
    with contextlib.ExitStack() as stack:
        old = W/"results/eval-newtpf-20261226"
        prior = W/"results/eval-step200-clean-20261227"
        locks = [old/".night.lock",old/".campaign.lock",R/".campaign.lock"]
        locks += [p for p in (prior/".night.lock",prior/".campaign.lock",R/".night.lock") if p.is_file()]
        for p in locks:
            f = stack.enter_context(p.open("rb"))
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("评测锁仍被占用，请先查看 status")
        preflight()
        if progress["phase"]=="complete":
            print("本轮已结束")
            return
        idle()
        PARENT.mkdir(mode=0o700,exist_ok=True)
        need(PARENT.resolve()==PARENT,"复测目录异常")
        previous = runs()
        if args.action=="run":
            need(not previous,"已有复测目录，请先查看 status，确认已退出后使用 resume")
            root = Path(tempfile.mkdtemp(prefix="s3-hot-"+time.strftime("%Y%m%d-%H%M%S")+"-",dir=PARENT))
        else:
            need(bool(previous),"无复测目录，请使用 run")
            root = previous[-1]
        print("复测目录",root,flush=True)
        hot(root)
        s4()


if __name__=="__main__":
    main()
