"""Node7 coordinator for the unattended two-host campaign. Python 3.9."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess as sp
import sys
import tempfile
import time

import pace_pair as p
import eval_runtime
import fourday_static as static

D = p.ROOT
FORK = "https://github.com/wangzili121/Qwen3.8-27B.git"
UPSTREAM = "https://github.com/co-agent-serving/Qwen3.8-27B.git"
RELEASE = "refs/heads/release/orthrus-4day-eval"
FALLBACKS = ("140bd0a1db7be8c67227c8cd9a4d29bbbe73a607",
             "1c043e19aa4046a5d626d7104298bdc58e57f426")
FIRST = "agent-orthrus-pace-64"
BASE = "2d62e260b1c048577f3d3e83c2b4635e54157ca0"
LABEL = "qwen38.deepspec.run="
CMD = [sys.executable, "-B", "-u", str(Path(__file__).resolve())]
REMOTE = [*p.SSH, "python3", "-B", "-u", str(Path(__file__).resolve())]
OLD = p.W / "pace-c64-bff43ef"
POOL = ["--prefix-cache-entries", "32", "--kv-pool-tokens", "1908736",
        "--kv-admission-budget-tokens", "1908736"]
TOOLS = ("fourday.py", "fourday_static.py", "pace_pair.py", "pace_client.py", "pace_bridge.py",
         "pace_service.sh", "agentx_capture.py", "cpu_layout.py", "eval_runtime.py",
         "newtpf_phase0.py", "ultimate-compat.py")
IDLE = re.compile(r"No running processes found in NPU ([0-7])\b")
BUSY = re.compile(r"(?i)(aiperf|vllm|benchmark|deepspec|agentx|orth(rus)?|mtp3|pypto|"
                  r"night_client|night\.py|article_night|c64\.py|pace_pair|v3_hot|relay\.py|"
                  r"serving\.api|uvicorn|ascend|npu|eval[-_.])")


def note(*args):
    print(time.strftime("%F %T"), *args, flush=True)


def invoke(args, timeout=45):
    return sp.check_output(args, text=True, timeout=timeout, stderr=sp.PIPE).strip()


def idle():
    if set(IDLE.findall(invoke(["npu-smi", "info"]))) != set("01234567"):
        return False
    entries = invoke(["docker", "ps", "--format", "{{.ID}} {{.Names}} {{.Image}} {{.Labels}}"])
    if BUSY.search(entries):
        return False
    for line in entries.splitlines():
        spec = invoke(["docker", "inspect", "-f", "{{json .HostConfig.Devices}} {{.HostConfig.Privileged}}",
                       line.split()[0]])
        if "/dev/davinci" in spec or "/dev/devmm_svm" in spec or "hisi_hdc" in spec:
            return False
    if re.search(r"qwen38-tp4-deepspec|[.](?:campaign|c64|night)[.]lock",
                 invoke(["lslocks", "-n", "-o", "PATH"])):
        return False
    for proc in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = proc.read_bytes().decode(errors="replace").split("\0")
        except (FileNotFoundError, ProcessLookupError):
            continue
        if not args or not args[0] or any(Path(x).name == "fourday.py" for x in args):
            continue
        if re.search(r"(?i)(aiperf|vllm|benchmark|deepspec|agentx|orthrus|mtp3|pypto|"
                     r"night_client|night\.py|article_night|c64\.py|pace_pair|v3_hot|relay\.py|"
                     r"serving\.api|uvicorn|bench\.py|eval[-_.])", " ".join(args)):
            return False
    return True


def both_idle():
    try:
        a = idle()
        b = invoke(REMOTE + ["idle"]) == "idle"
        return a and b
    except (OSError, sp.SubprocessError, ValueError):
        return False


def wait_idle(deadline):
    first = None
    while time.monotonic() < deadline:
        if both_idle():
            now = time.monotonic()
            if first is None:
                first = now
            if now - first >= 180:
                return True
        else:
            first = None
        note("waiting for both hosts", "idle seconds", int(time.monotonic()-first) if first else 0)
        time.sleep(60)
    return False


def plan():
    pairs = []
    for c in (64, 32):
        for policy, arms in (("pace", ("mtp3", "orthrus")), ("native", ("orthrus", "mtp3"))):
            pairs.append(tuple(f"agent-{arm}-{policy}-{c}" for arm in arms))
    pairs.extend([("agent-mtp3-pace-96", "agent-orthrus-pace-64-big"),
                  (None, "agent-orthrus-pace-96")])
    pairs.extend([("sample-orthrus-short", "sample-vllm-short"),
                  ("sample-orthrus-long", "sample-vllm-long"),
                  ("freeze-ar-long", None),
                  ("missing-mtp3-long", "missing-orthrus-long"),
                  ("scan-mtp3-short", "scan-orthrus-short"),
                  ("scan-mtp3-long", "scan-orthrus-long")])
    return pairs


def sync():
    p.require(invoke([*p.SSH, "hostname -s"]) == "node8", "node8 identity")
    invoke([*p.SSH, "mkdir", "-p", str(D)])
    p.copy_tree(D, list(TOOLS))


def install_stage(incoming):
    """Verify a complete node8 transfer before replacing either server tree."""
    p.require(incoming.parent == D and incoming.name.startswith(".stage-")
              and not incoming.is_symlink(), "invalid staging directory")
    try:
        for name in TOOLS:
            shutil.copyfile(D / name, incoming / name)
        sp.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=incoming, check=True)
        for name in ("mtp3", "orthrus"):
            p.install_source(incoming / name, D / name)
        for name in ("tokenizer_config.json", "revisions.json", "SHA256SUMS"):
            (incoming / name).replace(D / name)
    finally:
        shutil.rmtree(incoming)


def release_head():
    line = invoke(["git", "ls-remote", "--exit-code", FORK, RELEASE], timeout=90)
    rev, ref = line.split()
    p.require(ref == RELEASE and re.fullmatch("[0-9a-f]{40}", rev), "release HEAD")
    return rev


def candidates():
    try:
        head = (release_head(),)
    except (OSError, ValueError, sp.SubprocessError) as exc:
        note("release lookup failed", type(exc).__name__)
        head = ()
    return list(dict.fromkeys(head + FALLBACKS))


def stage(rev=None):
    rev = rev or release_head()
    with ThreadPoolExecutor(max_workers=2) as pool:
        base = pool.submit(p.fetch, "mtp3", BASE, UPSTREAM, BASE)
        p.fetch("orthrus", rev, FORK, rev, refresh=True)
        base.result()
    p.stage_tokenizer()
    metadata = D / "revisions.tmp"
    metadata.write_text(json.dumps(dict(orthrus=rev, mtp3=BASE, branch=RELEASE, step=200)))
    metadata.replace(D / "revisions.json")
    names = ["mtp3", "orthrus", "revisions.json", "tokenizer_config.json"]
    files = [D / name for name in [*TOOLS, *names]]
    with (D / "SHA256SUMS").open("w") as sums:
        for entry in files:
            for path in ([entry] if entry.is_file() else sorted(entry.rglob("*"))):
                if path.is_file():
                    sums.write(f"{p.sha(path)}  {path.relative_to(D)}\n")
    incoming = Path(p.remote("mktemp", "-d", str(D / ".stage-XXXXXX")))
    p.copy_tree(D, [*names, "SHA256SUMS"], target=incoming)
    invoke([*REMOTE, "install", str(incoming)], timeout=1800)
    note("release", rev, "upstream", BASE)


def profiles():
    return ([f"agent-{arm}-{policy}-64" for arm in ("mtp3", "orthrus") for policy in ("pace", "native")]
            + ["agent-orthrus-pace-64-big"]
            + [f"static-{arm}-{size}" for arm in ("orthrus", "mtp3", "ar") for size in ("short", "long")])


def check(cpu_only=False):
    assets = p.assets()
    identity, adapter, capacity = p.check(engines=(), cpu_only=cpu_only, verified_assets=assets)
    p.require(adapter == "local", "expected verified local bridge")
    def preview(job):
        with tempfile.TemporaryDirectory(dir=D) as case:
            args = service(job, Path(case), None, *assets[:2])
            cfg = json.loads(invoke(args, timeout=180))
            check_config(cfg, job, runtime=False)
            print(p.HOST, job, "OK", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(preview, profiles()))
    image = static.probe_vllm() if cpu_only and p.HOST == "node8" else None
    print(json.dumps([identity, capacity, image]), flush=True)


def checks(cpu_only=False):
    checklog = D / "preflight.log"
    action = "cpu-check" if cpu_only else "check"
    with checklog.open("a") as log, ThreadPoolExecutor(max_workers=2) as pool:
        results = []
        workers = [pool.submit(sp.run, [*command, action], text=True, capture_output=True, timeout=1200)
                   for command in (CMD, REMOTE)]
        for host, worker in zip(("node7", "node8"), workers):
            r = worker.result()
            log.write(r.stdout + r.stderr)
            p.require(r.returncode == 0, host + " preflight failed: " + r.stderr[-150:])
            results.append(json.loads(r.stdout.splitlines()[-1]))
            note(host, "11 configs OK, tokenizer + Weka 393 OK")
    p.require(results[0][0] == results[1][0], "model/Step200/client mismatch")
    if cpu_only:
        note("node8 vLLM-Ascend", results[1][2] or "SKIP: no usable local image")
        return
    group = p.select_group([r[1] for r in results])
    note("preflight OK", "group", group)
    return group


def jit_dir(method, group):
    rev = (D / method / ".revision").read_text().strip()
    dest = D / "jit" / (method + "-" + group + "-" + rev[:12])
    if dest.exists():
        return dest
    dest.mkdir(parents=True)
    for old in sorted(OLD.glob("w*-"+p.HOST+"-"+method)):
        rec = p.read(old / "identity.json") if (old / "identity.json").is_file() else {}
        if rec.get("image") != p.IMAGE or rec.get("placement",{}).get("cards") != group:
            continue
        cache = Path(rec.get("reused_jit") or old / "jit")
        if cache.is_dir() and cache.resolve().is_relative_to(OLD.resolve()) and any(cache.iterdir()):
            # PyPTO validates build identities on lookup. Never write into the older cache.
            sp.run(["cp", "-a", "--reflink=auto", str(cache) + "/.", str(dest)], check=True, timeout=600)
            note("JIT seed", cache, "prior revision", rec.get("revision"))
            break
    return dest


def service(job, case, placement, model, head):
    kind, method, mode, *rest = job.split("-")
    agent = kind == "agent"
    policy = mode if agent else "native"
    extra = POOL if rest[-1:] == ["big"] else [] if agent else ["--static", mode]
    if method == "vllm":
        p.require(placement is not None, "vLLM requires placement")
        return static.vllm_args(case, placement, model, mode)
    source = "mtp3" if method == "ar" else method
    jit = jit_dir(source, placement["cards"]) if placement else None
    return p.service_args(method, policy, case, model, head, placement, jit, extra)


def check_config(cfg, job, *, runtime=True):
    kind, method, mode, *rest = job.split("-")
    if kind == "agent":
        p.check_config(cfg, method, mode, runtime=runtime, expanded=rest[-1:] == ["big"])
    else:
        p.require(cfg["max_model_len"] == (4096 if mode=="short" else 262144)
                  and cfg["max_num_seqs"] == 32 and cfg["prefix_cache"] == (mode=="long")
                  and cfg["lazy_cpu_cache_gib"] == 0 and cfg["scheduler_policy"] == "native"
                  and cfg["mtp_draft_count"] == (3 if method=="mtp3" else 0), "static configuration")
        if not runtime:
            short = mode == "short"
            pool = 131072 if short else 1835008
            expected = dict(tp=4, max_output_tokens=2048 if short else 131072,
                            max_num_batched_tokens=2048 if short else 4096,
                            prefix_cache_entries=None if short else 64, lazy_host_hugepages=0,
                            kv_pool_tokens=pool, kv_admission_budget_tokens=pool, kv_page_tokens=128,
                            async_scheduling=False, max_queued_requests=128, queue_timeout_s=0,
                            execution_timeout_s=0)
            for key, value in expected.items():
                p.require(cfg[key] == value, job + " " + key)
            if method == "orthrus":
                orth = cfg["orthrus"]
                p.require(orth["dynamic_widths"] == [4, 8, 16] and orth["verify_max_candidates"] == 15
                          and not orth["host_prefix_mirror"] and orth["compact_heap"] == (not short)
                          and orth["sharded_embedding"] == (not short), job + " graph")


def agentx(job, case, model, status):
    _, method, policy, c, *rest = job.split("-")
    c = int(c)
    kv = status["tp4"]["cache"]["connector"]
    p.require(kv["name"] == "lazy" and kv["capacity_bytes_per_rank"] == 64 << 30, "host KV")
    p.protocol_probe(case, policy)
    p.warmup(case, status["config"]["served_model_name"], c)
    note("AgentX start", job)
    with (case / "client.log").open("w") as log:
        sp.run(p.client_args(case, model, policy, c), stdout=log, stderr=sp.STDOUT,
               check=True, timeout=10000)
    result = p.summarize(case, policy)
    result.update(concurrency=c, method=method, policy=policy, expanded=rest[-1:] == ["big"])
    p.save(case / "summary.json", result)
    p.require(not result["errors"][1] and not result["host_errors"], "server/host errors")
    note("window/overall", result["window"], result["overall"])


def clean(case):
    pidfile = case / "worker.pid"
    if pidfile.is_file():
        pid = int(pidfile.read_text())
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
            if pid != os.getpid() and argv[3:6] == [CMD[3], "worker", case.name]:
                os.kill(pid, signal.SIGTERM)
        except (FileNotFoundError, ProcessLookupError):
            pass
    ids = invoke(["docker", "ps", "-q", "--no-trunc", "--filter", "label="+LABEL+str(case)]).split()
    if ids:
        sp.run(["docker", "stop", "-t", "45", *ids], timeout=95, stdout=sp.DEVNULL, stderr=sp.DEVNULL)
    p.require(not invoke(["docker", "ps", "-q", "--filter", "label="+LABEL+str(case)]), "container remains")


def worker(job, group):
    case = D / job
    case.mkdir(mode=0o700)
    (case / "worker.pid").write_text(str(os.getpid()))
    with contextlib.ExitStack() as stack:
        lockdir = Path("/tmp/qwen38-tp4-deepspec-" + str(os.getuid()))
        lockdir.mkdir(exist_ok=True)
        campaign = p.newtpf_phase0.RUN if p.HOST == "node7" else p.B
        p.require(idle(), "host busy")
        for path in [campaign / ".campaign.lock", *(lockdir / f"npu{i}.lock" for i in range(8)),
                     lockdir / "port19070.lock"]:
            fcntl.flock(stack.enter_context(path.open("a")), fcntl.LOCK_EX | fcntl.LOCK_NB)
        placement = p.topology()[group]
        p.require(placement["local_reclaimable_gib"] >= 320, "NUMA memory")
        eval_runtime.check_ports()
        eval_runtime.wait_bind(19070)
        model, head, identity = p.assets()
        p.save(case / "identity.json", dict(job=job, placement=placement, head=identity,
                                            revisions=p.read(D/"revisions.json"), host=p.HOST))
        os.environ["BENCH_ENGINE_TOKEN"] = secrets.token_hex(32)
        args = service(job, case, placement, model, head)
        if not args:
            p.save(case/"skipped.json", {"reason":"vLLM-Ascend not installed"})
            note("skipped vLLM-Ascend")
            return
        if "-vllm-" not in job:
            preview = service(job, case, None, model, head)
            cfg = json.loads(invoke(preview, timeout=180))
            check_config(cfg, job, runtime=False)
            p.save(case/"config.json",cfg)
        log = stack.enter_context((case / "server.log").open("w"))
        server = sp.Popen(args, stdout=log, stderr=sp.STDOUT)
        try:
            if "-vllm-" in job:
                static.wait_vllm(server)
            else:
                status = eval_runtime.ready(server, p.URL, 2100)
                check_config(status["config"], job)
            if job.startswith("agent-"):
                agentx(job, case, model, status)
            else:
                static.run(job, case)
        finally:
            clean(case)
            server.wait(timeout=60)


def launch(pair, group, deadline):
    children = []
    exits = {}
    for job, command in zip(pair, (CMD, REMOTE)):
        if not job:
            continue
        log = (D/(job+".log")).open("w")
        try:
            proc = sp.Popen([*command, "worker", job, group], stdout=log, stderr=sp.STDOUT,
                            start_new_session=True)
            children.append((job, command, proc))
            note("start", job)
        except OSError as exc:
            note("worker failed to start", job, type(exc).__name__)
            exits[job] = 1
            p.save(D/(job+".exit.json"), {"exit": 1})
        finally:
            log.close()
    limit = min(deadline, time.monotonic() + (14400 if any(j and j.startswith("agent-") for j in pair) else 28800))
    for job, command, proc in children:
        try:
            rc = proc.wait(timeout=max(0, limit - time.monotonic()))
        except sp.TimeoutExpired:
            proc.terminate()
            rc = 124
        if rc:
            try:
                invoke([*command, "clean", job], timeout=125)
            except (OSError, sp.SubprocessError):
                note("cleanup failed", job)
        note("done", job, "exit", rc)
        exits[job] = rc
        p.save(D/(job+".exit.json"), {"exit":rc})
        try:
            record = json.loads(invoke([*command, "collect", job], timeout=90))
            record["exit"] = rc
            p.save(D/(job+".results.json"), record)
        except (OSError, ValueError, sp.SubprocessError) as exc:
            note("collect", job, type(exc).__name__)
    return exits


def compare():
    results = {f.name.split(".")[0]: p.read(f) for f in D.glob("*.results.json")}
    pairs = {}
    for job, data in results.items():
        if "-orthrus-" not in job or job.endswith("-big"):
            continue
        baseline = "vllm" if job.startswith("sample-") else "mtp3"
        base = results.get(job.replace("-orthrus-", "-" + baseline + "-"), {})
        if job.startswith("agent-") and not data["exit"] and not base.get("exit", 1):
            pairs[job] = {key + "_gain_pct": round(100*(data["summary"][key]/base["summary"][key]-1), 2)
                          for key in ("window", "overall") if base["summary"][key] > 0}
        for label, row in data["points"].items():
            ref = base.get("points", {}).get(label)
            if ref and ref["fixture"] == row["fixture"] and ref["tokens"] == row["tokens"] and ref["tok_s"] > 0:
                key = "sample-vllm/" + label if baseline == "vllm" else label
                pairs[key] = round(100*(row["tok_s"]/ref["tok_s"]-1), 2)
    temp = D / "comparison.tmp"
    temp.write_text(json.dumps(pairs, indent=2))
    temp.replace(D/"comparison.json")


def archive(rev, reason, *, first=False):
    p.require(re.fullmatch("[0-9a-f]{40}", rev), "invalid archive revision")
    dest = D / "failed" / rev
    dest.mkdir(parents=True, exist_ok=True)
    if p.HOST == "node8":
        clean(D / FIRST)
        if (D / FIRST).exists():
            (D / FIRST).rename(dest / FIRST)
        return
    note("candidate failed", rev, reason)
    p.save(dest / "failure.json", {"revision": rev, "reason": reason})
    if (D / "preflight.log").exists():
        (D / "preflight.log").rename(dest / "preflight.log")
    if first:
        invoke([*REMOTE, "archive", rev], timeout=150)
        for suffix in (".log", ".exit.json", ".results.json"):
            path = D / (FIRST + suffix)
            if path.exists():
                path.rename(dest / path.name)


def start_campaign(deadline):
    """Keep the first MTP3 result across Orthrus retries."""
    first_pair = plan()[0]
    previous = None
    for rev in candidates():
        if time.monotonic() >= deadline or (not both_idle() and not wait_idle(deadline)):
            return None
        try:
            stage(rev)
            group = checks()
        except (OSError, ValueError, KeyError, sp.SubprocessError) as exc:
            archive(rev, "preflight " + type(exc).__name__ + " " + str(exc)[:150])
            continue
        pair = first_pair if previous is None else (None, FIRST)
        previous = rev
        exits = launch(pair, group, deadline)
        if exits.get(FIRST) == 0:
            compare()
            return group
        archive(rev, "first Orthrus exit " + str(exits.get(FIRST)), first=True)
    if previous is None:
        note("no validated release")
        return None
    # The first workload failed on all usable revisions. Keep later jobs independent.
    note("first Orthrus exhausted, continuing with last validated revision", previous)
    if time.monotonic() >= deadline or (not both_idle() and not wait_idle(deadline)):
        return None
    stage(previous)
    return checks()


def dry_run():
    # The child imports all paths from its disposable directory, including the HF cache.
    marker = D / "dry-run.ok"
    marker.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dry-", dir=D) as temp:
        work = Path(temp)
        for name in TOOLS:
            shutil.copyfile(D / name, work / name)
        p.require(invoke([*p.SSH, "hostname -s"]) == "node8", "node8 identity")
        p.remote("mkdir", "-p", str(D), "&& mkdir", str(work))
        try:
            sp.run([sys.executable, "-B", "-u", str(work / "fourday.py"), "preview"], check=True)
        finally:
            if (work / "preflight.log").exists():
                shutil.copyfile(work / "preflight.log", D / "dry-run.log")
            p.remote("rm", "-rf", "--", str(work))
    marker.write_text("OK\n")
    note("dry-run OK", D)


def preview():
    sync()
    stage()
    with ThreadPoolExecutor(max_workers=2) as pool:
        fixtures = pool.submit(static.prepare, strict=True)
        checks(cpu_only=True)
        note("fixtures + lengths verified on both hosts", fixtures.result(), "datasets")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run","idle","check","worker","clean","collect","install",
                                            "dry-run","preview","cpu-check","archive"])
    parser.add_argument("job", nargs="?")
    parser.add_argument("group", nargs="?", choices=p.GROUPS)
    args = parser.parse_args()
    if args.action == "idle":
        print("idle" if idle() else "busy")
        return
    if args.action in ("check", "cpu-check"):
        check(cpu_only=args.action == "cpu-check")
        return
    if args.action == "archive":
        p.require(p.HOST == "node8" and args.job, "node8 archive only")
        archive(args.job, "first Orthrus")
        return
    if args.action == "install":
        p.require(p.HOST == "node8" and args.job, "node8 staging only")
        install_stage(Path(args.job))
        return
    if args.action in ("worker","clean","collect"):
        p.require(args.job and args.job in {j for pair in plan() for j in pair}, "unknown job")
        if args.action == "worker":
            worker(args.job, args.group)
        elif args.action == "collect":
            case = D / args.job
            summary = case/"summary.json"
            print(json.dumps(dict(summary=p.read(summary) if summary.exists() else {},
                                  points={f.parent.name:p.read(f) for f in case.glob("*/result.json")},
                                  exit=0)))
        else:
            clean(D / args.job)
        return
    p.require(p.HOST == "node7", "node7 only")
    if args.action == "dry-run":
        dry_run()
        return
    if args.action == "preview":
        preview()
        return
    note("quiet period 86400 seconds")
    time.sleep(86400)
    deadline = time.monotonic() + 3 * 86400
    # The peer must have the read-only idle probe before the first poll.
    while time.monotonic() < deadline:
        try:
            sync()
            break
        except (OSError, ValueError, sp.SubprocessError) as exc:
            note("probe sync failed", type(exc).__name__)
            time.sleep(60)
    if not wait_idle(deadline):
        return
    group = start_campaign(deadline)
    if group is None:
        return
    prepared = False
    for pair in plan()[1:]:
        if time.monotonic() >= deadline:
            break
        if not both_idle() and not wait_idle(deadline):
            break
        try:
            if not prepared and pair[0] and pair[0].startswith(("sample-", "freeze-", "missing-", "scan-")):
                static.prepare()
                prepared = True
            if pair[0] == "missing-mtp3-long":
                static.transfer()
            launch(pair, group, deadline)
            compare()
        except Exception as exc:
            note("task error", pair, type(exc).__name__, str(exc)[:160])
    note("queue finished")


if __name__ == "__main__":
    main()
