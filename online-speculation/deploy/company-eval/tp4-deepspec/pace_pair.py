"""Isolated two-host PR12/Orthrus AgentX assessment. Run coordinator on node7."""
import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess as sp
import sys
import tempfile
import time
import threading
from urllib.request import build_opener, ProxyHandler, Request

import cpu_layout
import pace_bridge
import newtpf_phase0
import eval_runtime
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
W = Path("/workspace/models/wangzili/orthrus-eval-work")
B = W / "article50-node8-RJyVM3"
AIP = W / "tp4-deepspec/aiperf"
DATA = Path("hub/datasets--semianalysisai--cc-traces-weka-062126-256k")
TRACE = AIP / DATA / "snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl"
TRACE_SHA = "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef"
BRIDGE = "d484cedc3891df83db9ebb9322fc65d17a7c60c7691302ad69ffff77536189f3"
PIN = "98752784548b777b2377a9084411c3716eb341d6"
MTP = "ada33f24ad6335b6d11db9f53187b17e20c51b9a"
ORTH = "1c043e19aa4046a5d626d7104298bdc58e57f426"
BRANCH = "refs/heads/feat/orthrus-tp4-pace-v2"
IMAGE = "sha256:36f13578512bd909a9181981d6c09c836e89781b201a643b92c80266d6f48887"
CLIENT = "sha256:d5492ecfdb3071ff2d4bae3f849245014c54b63035d9eefb35243869461ddae1"
SSH = ["ssh", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "root@7.150.0.37"]
HOST = socket.gethostname().split(".")[0]
URL = "http://127.0.0.1:19070"
GROUPS = ("4567", "0123")
LOCAL_MIN_GIB = 320
ARMS = {"node7": ("mtp3", "orthrus"), "node8": ("orthrus", "mtp3")}
SCRIPTS = ("pace_bridge.py", "pace_pair.py", "pace_service.sh", "agentx_capture.py", "cpu_layout.py",
           "eval_runtime.py", "newtpf_phase0.py", "ultimate-compat.py", "pace_client.py")


def require(value, reason):
    if not value:
        raise ValueError(reason)


def out(*args, **kwargs):
    return sp.check_output(args, text=True, timeout=kwargs.pop("timeout", 60), **kwargs).strip()


def remote(*args):
    return out(*SSH, *args, timeout=1800)


def sha(file):
    digest = hashlib.sha256()
    with file.open("rb") as data:
        for chunk in iter(lambda: data.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def assets():
    if HOST == "node7":
        prev = W / "results/eval-step200-v3-20261228"
        head = Path(read(prev / "service-identity.json")["head"])
        model = W.parent / "Qwen3.8-27B"
    else:
        head = B / "tools-clean-v2-8e516b695541a6b925a75abc7d75998eda8b4824-step200/head"
        model = B / "model"
    meta = read(head / "conversion.json")
    manifest = read(head / "manifest.json")
    require(meta["training_step"] == 200 and manifest["tp_size"] == 2
            and manifest["block_size"] == 32, "Step200 TP2 K32")
    names = ["rank0.safetensors", "rank1.safetensors"]
    for name in names:
        require(sha(head / name) == meta["rank_sha256"][name], "TP2 SHA256")
    files = ["config.json", "model.safetensors.index.json", "tokenizer.json"]
    identity = {name: sha(model / name) for name in files}
    require(identity[files[0]] == manifest["base_config_sha256"]
            and identity[files[1]] == manifest["base_index_sha256"], "base model")
    identity.update(head=sha(head / "manifest.json"), ranks=meta["rank_sha256"],
                    raw=meta["input_rank_sha256"])
    return model, head, identity


def verify_image(image):
    require(out("docker", "image", "inspect", "-f", "{{.Id}}", image) == image, "image")


def install_source(path, dest):
    """Publish a verified checkout, keeping the prior one until the rename succeeds."""
    if not dest.exists():
        path.rename(dest)
        return
    backup = path.parent / ("previous-" + dest.name)
    dest.rename(backup)
    try:
        path.rename(dest)
    except OSError:
        backup.rename(dest)
        raise


def fetch(method, revision, repo, ref, *, refresh=False):
    dest = ROOT / method
    if dest.exists():
        if (dest / ".revision").read_text().strip() == revision:
            return
        require(refresh and method == "orthrus", "existing revision")
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        git = ["git", "-C", temp]
        sp.run(git + ["init", "-q"], check=True)
        sp.run(git + ["fetch", "-q", "--depth=1", repo, ref], check=True, timeout=240)
        require(out(*git, "rev-parse", "FETCH_HEAD") == revision, "upstream revision changed")
        sp.run(git + ["checkout", "-q", "--detach", revision], check=True)
        path = Path(temp) / "pypto-serving-qwen3.8-27B-tp4"
        require((path / "pypto.pin").read_text().strip() == PIN, "PyPTO pin")
        if method == "orthrus":
            config = (path / "serving/orthrus/config.py").read_text()
            checkpoint = (path / "serving/orthrus/checkpoint.py").read_text()
            if "TRAINED_BLOCK_SIZES" not in config or "TRAINED_BLOCK_SIZES" not in checkpoint:
                importlib.import_module("ultimate-compat").adapt_k32(path)
        (path / ".revision").write_text(revision + "\n")
        install_source(path, dest)


def copy_tree(base, names, *, target=None):
    with sp.Popen(["tar", "-C", base, "-cf", "-", *names], stdout=sp.PIPE) as pack:
        sp.run([*SSH, "tar", "-C", str(target or base), "-mxf", "-"], stdin=pack.stdout,
               check=True, timeout=1800)
        require(pack.wait() == 0, "tar")


def stage_tokenizer():
    config = W.parent / "Qwen3.8-27B/tokenizer_config.json"
    if not config.is_file():
        config = AIP / "hub/models--co-agent-serving--Qwen3.8-27B/snapshots" / sha(
            W.parent / "Qwen3.8-27B/tokenizer.json") / "tokenizer_config.json"
    shutil.copyfile(config, ROOT / "tokenizer_config.json")


def sync(rev):
    require(HOST == "node7" and remote("hostname -s") == "node8", "hosts")
    require(re.fullmatch("[0-9a-f]{40}", rev), "full Orthrus SHA")
    fork = "https://github.com/wangzili121/Qwen3.8-27B.git"
    require(out("git", "ls-remote", fork, BRANCH).split()[0] == rev, "Orthrus HEAD changed")
    fetch("mtp3", MTP, "https://github.com/co-agent-serving/Qwen3.8-27B.git", MTP)
    fetch("orthrus", rev, fork, rev)
    require(sha(TRACE) == TRACE_SHA, "traces SHA")
    client = Path((AIP / "client-pr28").read_text().strip())
    require(client.is_relative_to(AIP) and (client / "bin/aiperf").is_file(), "AIPerf path")
    verify_image(IMAGE)
    verify_image(CLIENT)
    remote("mkdir -p", str(ROOT), str(AIP))
    require(not remote("test -e", str(ROOT / "w1-node8-orthrus"), "&& echo busy || true")
            and not (ROOT / "w1-node7-mtp3").exists(), "existing campaign")
    stage_tokenizer()
    names = [*SCRIPTS, "mtp3", "orthrus", "tokenizer_config.json"]
    if verify_adapter() == "upstream":
        names.append("adapter")
    files = [ROOT / name for name in names]
    checks = {str(p.relative_to(ROOT)): sha(p) for f in files
              for p in ([f] if f.is_file() else sorted(f.rglob("*"))) if p.is_file()}
    (ROOT / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in checks.items()))
    copy_tree(ROOT, [*names, "SHA256SUMS"])
    remote("cd", str(ROOT), "&& sha256sum -c --quiet SHA256SUMS")
    if remote("test -f", str(TRACE), "&& sha256sum", str(TRACE), "|| true").split()[:1] != [TRACE_SHA]:
        require(not remote("test -e", str(AIP / DATA), "&& echo exists || true"), "node8 dataset conflict")
        copy_tree(AIP, [str(DATA)])
    if remote("test -x", str(client / "bin/aiperf"), "&& echo yes || true") != "yes":
        require(not remote("test -e", str(client), "&& echo exists || true"), "node8 client conflict")
        copy_tree(AIP, [str(client.relative_to(AIP))])
    require(remote("sha256sum", str(client / "packages.txt")).split()[0] == sha(client / "packages.txt"),
            "client package mismatch")
    require(remote("sha256sum", str(client / "bin/aiperf")).split()[0] == sha(client / "bin/aiperf"),
            "client entry mismatch")
    require(remote("test ! -e", str(AIP / "client-pr28"), "|| cat", str(AIP / "client-pr28"))
            in ("", str(client)), "node8 client path differs")
    remote("test -e", str(AIP / "client-pr28"), "|| printf '%s\\n'", str(client), ">", str(AIP / "client-pr28"))
    if remote("docker image inspect -f '{{.Id}}'", CLIENT, "2>/dev/null || true") != CLIENT:
        with sp.Popen(["docker", "save", CLIENT], stdout=sp.PIPE) as pack:
            sp.run([*SSH, "docker load"], stdin=pack.stdout, check=True, timeout=1800)
            require(pack.wait() == 0, "client image transfer")
    require(remote("sha256sum", str(TRACE)).split()[0] == TRACE_SHA, "node8 trace SHA")
    print("两机源码、轨迹、客户端基础环境已同步", rev[:8], flush=True)


def verify_adapter():
    root = ROOT / "adapter"
    if not root.exists():
        return "local"
    files = list(root.rglob("pace_bridge.py"))
    require(len(files) == 1 and sha(files[0]) == BRIDGE, "pace_bridge SHA")
    require((root / "aiperf/__init__.py").exists(), "adapted aiperf package")
    text = "\n".join(f.read_text(errors="replace") for f in root.rglob("*.py"))
    for field in ("job_id", "this_func_call", "parent_func_calls", "cache_salt",
                  "program-terminal", "TP4_AGENTX_LEDGER", "TP4_AGENTX_CONTROL"):
        require(field in text, "missing " + field)
    return "upstream"


def local_nodes(mapping, packages, distances, group="4567"):
    """Use direct PCI locality for each quartet. A quartet may span packages."""
    require(set(mapping) == set(range(8)), "PCI topology")
    require(all(n in packages for n in mapping.values()), "unknown PCI NUMA: " + str(mapping))
    groups = [{mapping[i] for i in group} for group in (range(4), range(4, 8))]
    require(groups[0].isdisjoint(groups[1]), "overlapping PCI groups: " + str(mapping))
    require(set(packages) == set(distances) and all(len(row) > max(packages)
            for row in distances.values()), "incomplete NUMA distances")
    index = 1 if group == "4567" else 0
    near, far = groups[index], groups[1 - index]
    nodes = {n for n, row in distances.items()
             if min(row[x] for x in near) < min(row[x] for x in far)}
    require(near <= nodes and nodes.isdisjoint(far),
            "ambiguous " + group + " locality: " + str(mapping))
    return nodes


def local_memory(nodes, node_root):
    # Keep the original estimate and count only half of clean active file pages.
    # Exclude dirty/writeback pages and leave 64 GiB above the four host pools.
    base = active = 0
    for node in nodes:
        lines = (node_root / f"node{node}/meminfo").read_text()
        fields = {k: int(v) for k, v in re.findall(r"Node \d+ (\S+):\s+(\d+) kB", lines)}
        base += fields["MemFree"] + fields["Inactive(file)"] + fields["SReclaimable"]
        active += max(0, fields.get("Active(file)", 0) - fields.get("Dirty", 0) - fields.get("Writeback", 0))
    return base >> 20, (base + active // 2) >> 20


def select_group(capacity):
    for group in GROUPS:
        if all(host[group] >= LOCAL_MIN_GIB for host in capacity):
            return group
    raise ValueError("no common quartet >=320 GiB: " + str(capacity))


def topology():
    smi = out("npu-smi", "info")
    require(all(re.search(r"No running processes found in NPU %d\b" % i, smi)
                for i in range(8)), "NPU busy")
    pci = Path("/sys/bus/pci/devices")
    devices = re.findall(r"^\|\s*(\d+)\s+910[^|]*\|[^\n]*\n\|\s*\d+\s*\|\s*([0-9a-f:.]+)",
                         smi, re.I | re.M)
    require(len(devices) == 8, "PCI topology")
    sysfs = Path("/sys/devices/system")
    node_root = sysfs / "node"
    by_node = {int(f.parent.name[4:]): cpu_layout.parse(f.read_text().strip())
               for f in node_root.glob("node[0-9]*/cpulist") if f.read_text().strip()}
    packages = {}
    for n, cores in by_node.items():
        package = int((sysfs / f"cpu/cpu{min(cores)}/topology/physical_package_id").read_text())
        require(package >= 0, "unknown CPU socket")
        packages[n] = package
    mapping = {}
    for i, address in devices:
        path = pci / address.lower()
        node = int((path / "numa_node").read_text())
        if node < 0:
            nearby = cpu_layout.parse((path / "local_cpulist").read_text().strip())
            candidates = [n for n, cores in by_node.items() if cores.intersection(nearby)]
            if len({packages[n] for n in candidates}) == 1:
                node = candidates[0]
        mapping[int(i)] = node
    distances = {n: list(map(int, (node_root / f"node{n}/distance").read_text().split()))
                 for n in by_node}
    mem = Path("/proc/meminfo").read_text()
    available = int(re.search(r"MemAvailable:\s+(\d+)", mem)[1]) >> 20
    thp = Path("/sys/kernel/mm/transparent_hugepage")
    values = {key: (thp / key).read_text().strip() for key in ("enabled", "shmem_enabled")}
    require(available >= 384, f"global={available} GiB")
    require("[never]" not in values["enabled"] and "[deny]" not in values["shmem_enabled"], "THP disabled")
    cgroup = Path("/sys/fs/cgroup")
    candidates = [cgroup / "memory.max", cgroup / "memory/memory.limit_in_bytes"]
    limit = next((f.read_text().strip() for f in candidates if f.is_file()), "unknown")
    require(limit == "max" or (limit.isdigit() and int(limit) >= 384 << 30), "host cgroup memory")
    placements = {}
    for group in GROUPS:
        nodes = local_nodes(mapping, packages, distances, group)
        local = set().union(*(by_node[n] for n in nodes)).intersection(os.sched_getaffinity(0))
        require(local, "no CPUs on local NUMA nodes")
        base, estimate = local_memory(nodes, node_root)
        placements[group] = dict(cards=group, cpus=",".join(map(str, sorted(local))),
                                 host_limit=limit, pci_numa=mapping, packages=packages,
                                 mems=",".join(map(str, sorted(nodes))), available_gib=available,
                                 local_base_gib=base, local_reclaimable_gib=estimate, thp=values)
    return placements


def service_args(method, policy, case, model, head, placement=None, jit=None, extra=()):
    source = ROOT / ("mtp3" if method == "ar" else method)
    if placement:
        source = shutil.copytree(source, case / "source")
    args = ["docker", "run", "--rm", "--init", "--pull=never", "--runtime=runc",
            "--entrypoint", "/bin/bash", "-v", str(model) + ":/model:ro", "-v", str(head) + ":/head:ro",
            "-v", str(ROOT / "pace_service.sh") + ":/launch.sh:ro", "-v", str(case) + ":/case",
            "-v", str(source) + ":/src:" + ("rw" if placement else "ro"), "-w", "/src"]
    if placement:
        args += ["--network=host", "--shm-size=96g", "--cpuset-cpus", placement["cpus"],
                 "--cpuset-mems", placement["mems"], "--name", "pace-" + case.name,
                 "--label", "qwen38.deepspec.run=" + str(case), "-e", "BENCH_ENGINE_TOKEN"]
        for dev in ("davinci_manager", "devmm_svm", "hisi_hdc"):
            args += ["--device", "/dev/" + dev]
        if jit:
            args += ["-v", str(jit) + ":/case/jit:rw"]
        args += ["-e", "ASCEND_VISIBLE_DEVICES=" + ",".join(placement["cards"])]
        for i, physical in enumerate(placement["cards"]):
            args += ["--device", f"/dev/davinci{physical}:/dev/davinci{i}"]
    else:
        args += ["--network=none"]
    for path in ("/usr/local/Ascend/driver", "/usr/local/dcmi", "/etc/ascend_install.info"):
        if Path(path).exists():
            args += ["-v", path + ":" + path + ":ro"]
    args += [IMAGE, "/launch.sh", method, policy, *extra]
    return args if placement else args + ["--check-config"]


def check_config(cfg, method, policy, *, runtime=False, expanded=False):
    expected = dict(tp=4, dp=1, ep=1, max_model_len=262144, max_num_seqs=32,
                    max_num_batched_tokens=4096, max_output_tokens=131072, kv_page_tokens=128,
                    kv_pool_tokens=1835008, kv_admission_budget_tokens=1835008,
                    prefix_cache=True, prefix_cache_entries=64, prefix_cache_policy="lru",
                    lazy_cpu_cache_gib=64, lazy_host_hugepages=1, lazy_offload_mode="lazy",
                    lazy_online_chunk_budget=2, lazy_min_offload_tokens=4096,
                    max_queued_requests=0, queue_timeout_s=0, execution_timeout_s=0,
                    scheduler_policy=policy, mtp_draft_count=3 if method == "mtp3" else 0,
                    async_scheduling=method == "mtp3" and policy == "pace")
    if expanded:
        expected.update(prefix_cache_entries=32, kv_pool_tokens=1908736, kv_admission_budget_tokens=1908736)
    require(cfg["served_model_name"] == "Qwen3.8-27B-PyPTO", "served model")
    for key, value in expected.items():
        require(cfg[key] == value, "config " + key)
    if method == "orthrus" and not runtime:
        orth = cfg["orthrus"]
        require(orth["dynamic_widths"] == [4, 8, 16] and orth["verify_max_candidates"] == 15
                and orth["block_size"] == 16 and not orth["host_prefix_mirror"]
                and orth["sharded_embedding"] and orth["compact_heap"], "Orthrus graph")


def check(engines=("mtp3", "orthrus"), *, cpu_only=False, verified_assets=None):
    verify_image(IMAGE)
    verify_image(CLIENT)
    sp.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=ROOT, check=True)
    require(sha(TRACE) == TRACE_SHA, "trace")
    model, head, identity = verified_assets or assets()
    adapter = verify_adapter()
    client = Path((AIP / "client-pr28").read_text().strip())
    require((client / "bin/aiperf").is_file(), "client")
    env = ["docker", "run", "--rm", "--pull=never", "--runtime=runc", "--network=none",
           "-v", f"{AIP}:{AIP}:ro", "-v", f"{ROOT}:/eval:ro", "-e", "PYTHONPATH=/eval/adapter",
           "--entrypoint", str(client / "bin/python"), CLIENT, "-B", "-c"]
    result = out(*env, "import importlib.metadata as m, aiperf; print(m.version('aiperf'),aiperf.__file__)")
    require(result.splitlines()[-1].startswith("0.13.0 "), "AIPerf version")
    require(("/eval/adapter/aiperf/" in result) == (adapter == "upstream"), "adapter import")
    if adapter == "local":
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            test_cmd = client_args(Path(temp), model, "native", offline=True)
            try:
                verified = out(*test_cmd, "--verify", timeout=600, stderr=sp.STDOUT)
            except sp.CalledProcessError as exc:
                details = exc.output or ""
                with tempfile.NamedTemporaryFile(mode="w", prefix="preflight-", suffix=".log",
                                                 dir=ROOT, delete=False) as log:
                    log.write(details)
                reasons = re.findall(r"\b[A-Za-z]+(?:Error|Exception)\b", details)
                where = re.findall(r"AgentX (?:JSONL line|row|dataset size) \d+:? [a-zA-Z_ ]+", details)
                raise ValueError("client offline preflight: " + ",".join(reasons[-4:] + where[-1:])) from exc
            require("offline tokenizer OK, AgentX 393 roots" in verified, "offline preflight")
            print(HOST, "tokenizer OK, AgentX 393 roots", flush=True)
    if engines:
        check_services(model, head, engines)
    capacity = {}
    if not cpu_only:
        placements = topology()
        capacity = {g: item["local_reclaimable_gib"] for g, item in placements.items()}
        print(HOST, "local GiB", capacity, "adapter", adapter)
    identity.update(tokenizer_config=sha(ROOT / "tokenizer_config.json"),
                    sources=sha(ROOT / "SHA256SUMS"), client=sha(client / "bin/aiperf"),
                    packages=sha(client / "packages.txt"))
    return identity, adapter, capacity


def check_services(model, head, engines):
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        case = Path(temp)
        args = service_args("mtp3", "pace", case, model, head)
        out(*args[:-4], "-ec", "source /opt/runtime-env.sh; export TORCH_DEVICE_BACKEND_AUTOLOAD=0; "
            "/opt/orthrus-runtime/bin/python -B -c 'import pypto, torch, safetensors, uvicorn, fastapi'",
            timeout=120)
        for method in engines:
            for policy in ("pace", "native"):
                cfg = json.loads(out(*service_args(method, policy, case, model, head), timeout=120))
                check_config(cfg, method, policy)
                print(HOST, method, policy, "config OK", "async", int(cfg["async_scheduling"]))


def client_args(case, model, policy, concurrency=64, *, offline=False):
    client = Path((AIP / "client-pr28").read_text().strip())
    hf = ROOT / "agentx-hf"
    hf.mkdir(mode=0o700, exist_ok=True)
    env = dict(HOME=case, PYTHONPATH="/eval/adapter:/eval", PYTHONDONTWRITEBYTECODE=1,
               HF_HOME=hf, HF_HUB_CACHE=hf / "hub", HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1,
               TRANSFORMERS_OFFLINE=1, TOKENIZERS_PARALLELISM="false", NO_PROXY="127.0.0.1,localhost",
               OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1,
               AIPERF_DATASET_CONFIGURATION_TIMEOUT=3600, AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=3700,
               AIPERF_RECORD_PROGRESS_STALL_TIMEOUT=21600, AIPERF_HTTP_KEEPALIVE_TIMEOUT=4,
               AIPERF_DATASET_WEKA_PARALLEL_WORKERS=12, AIPERF_DATASET_MMAP_CACHE_DIR=case / "mmap",
               TP4_AGENTX_RUN=case.name, TP4_AGENTX_TRACE=TRACE, TP4_AGENTX_LEDGER=case / "ledger.jsonl",
               AGENTX_CAPTURE_DIR=case, AGENTX_CAPTURE_URL=URL, AGENTX_CONCURRENCY=concurrency)
    args = ["docker", "run", "--rm", "--init", "--pull=never", "--runtime=runc",
            "--network=none" if offline else "--network=host",
            "--name", "client-" + case.name, "--label", "qwen38.deepspec.run=" + str(case),
            "-v", f"{ROOT}:/eval:ro", "-v", f"{model}:/model:ro", "-v", f"{AIP}:{AIP}:ro",
            "-v", f"{hf}:{hf}:rw", "-v", f"{case}:{case}:rw", "--entrypoint", str(client / "bin/python")]
    if policy == "pace":
        env["TP4_AGENTX_CONTROL"] = URL + "/internal/benchmark"
        args += ["-e", "BENCH_ENGINE_TOKEN"]
    for key, value in env.items():
        args += ["-e", f"{key}={value}"]
    return args + [CLIENT, "-B", "/eval/pace_client.py"]


def summarize(case, policy):
    before, after = [read(case / f"metrics-{name}.txt") for name in ("before", "after")]
    start = before["_agentx_capture"]["boundary_ns"]
    end = after["_agentx_capture"]["boundary_ns"]
    require(end - start >= 3600 * 10**9, "short profiling window")
    require((case / "ledger.jsonl").stat().st_size > 0, "missing tree ledger")
    profiles = list((case / "artifacts").rglob("profile_export_aiperf.json"))
    require(len(profiles) == 1, "profile export")
    profile = read(profiles[0])
    def metric(key, field="avg"):
        return profile[key][field]

    def latency(key, scale):
        return [round(metric(key, p) / scale, 2) for p in ("p50", "p95")]

    def delta(*keys):
        a, b = after, before
        for key in keys:
            a, b = a[key], b[key]
        require(a >= b, "counter rollback")
        return a - b

    def cache(key):
        return delta("tp4", "cache", key)

    def lazy(key):
        return delta("tp4", "cache", "connector", key)

    count = terminals = 0
    with (case / "events.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if not start <= row["wall_time_ns"] <= end:
                continue
            if row["event"] == "token_ready" and row["wall_time_ns"] < start + 3600 * 10**9:
                count += 1
            if row["event"] == "pace.program_terminal":
                terminals += 1
    require(count > 0, "missing token events")
    ledger = [json.loads(line) for line in (case / "ledger.jsonl").read_text().splitlines()]
    drains = [row["job_id"] for row in ledger if row["event"] == "drain"]
    skipped = sum(row["event"] == "drain_skipped" for row in ledger)
    acks = [row["job_id"] for row in ledger if row["event"] == "terminal" and row["released"]]
    require(sorted(acks) == (sorted(drains) if policy == "pace" else []), "terminal reconciliation")
    scheduler = after["scheduler"]
    require(not scheduler["active"] and not scheduler["queued"], "not drained")
    errors = delta("requests", "errors")
    cancelled = delta("requests", "cancelled")
    client_errors = profile.get("error_request_count", {}).get("avg")
    client_cancelled = profile.get("cancelled_request_count", {}).get("avg")
    result = dict(window=round(count / 3600, 2), overall=round(metric("output_token_throughput"), 2),
                  ttft_s=latency("time_to_first_token", 1000), tpot_ms=latency("inter_token_latency", 1),
                  client_hit_pct=round(metric("overall_usage_prompt_cache_read_pct"), 2),
                  server_hit_pct=round(100 * cache("prefix_cache_hits_tokens") / cache("prefix_cache_queries_tokens"), 2),
                  store_s=round(lazy("store_ns") / 1e9, 3), restore_s=round(lazy("load_ns") / 1e9, 3),
                  stores=lazy("cpu_stores"), loads=lazy("cpu_loads"), restored=lazy("cpu_restored_tokens"),
                  preemptions=scheduler.get("preemptions"), terminals=terminals,
                  drained_trees=len(drains), skipped_trees=skipped, terminal_acks=len(acks),
                  peak_hbm_gib=round(max(m.get("sampled_peak_hbm_bytes", m.get("used_hbm_bytes", 0))
                                        for m in after["tp4"]["memory"]) / (1 << 30), 2),
                  end_host_gib_per_rank=round(after["tp4"]["cache"]["connector"]["used_bytes_per_rank"]
                                              / (1 << 30), 2),
                  errors=[client_errors, errors], cancelled=[client_cancelled, cancelled],
                  host_errors=lazy("cpu_store_errors") + lazy("cpu_load_errors"),
                  completed=delta("requests", "completed"), duration_s=round((end - start) / 1e9, 2))
    return result


def protocol_probe(case, policy):
    root = "probe-" + secrets.token_hex(12)
    os.environ.update(TP4_AGENTX_RUN=case.name + "-probe", TP4_AGENTX_LEDGER=str(case / "probe.jsonl"))
    os.environ.pop("TP4_AGENTX_CONTROL", None)
    if policy == "pace":
        os.environ["TP4_AGENTX_CONTROL"] = URL + "/internal/benchmark"
    opener = build_opener(ProxyHandler({}))
    for idx in range(2):
        info = SimpleNamespace(root_correlation_id=root, x_correlation_id=root, turn_index=idx)
        payload = dict(model="Qwen3.8-27B-PyPTO", messages=[dict(role="user", content="test")],
                       temperature=0, max_tokens=8, ignore_eos=True, stream=False)
        pace_bridge.request(info, payload)
        require(payload["parent_func_calls"] == ([root + ":0"] if idx else []), "tree metadata")
        req = Request(URL + "/v1/chat/completions", json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
        with opener.open(req, timeout=180) as res:
            require(json.load(res)["usage"]["completion_tokens"] == 8, "probe reply")
        pace_bridge.returned(info, True)
    for _ in range(100):
        state = eval_runtime.get(URL + "/metrics")["scheduler"]
        if not state["active"] and not state["queued"]:
            break
        time.sleep(0.2)
    else:
        raise ValueError("probe not drained")
    pace_bridge.drain(root)
    events = [json.loads(line) for line in (case / "probe.jsonl").read_text().splitlines()]
    require(any(row["event"] == "drain" and row["calls"] == 2 for row in events), "probe drain")
    if policy == "pace":
        require(events[-1]["event"] == "terminal" and events[-1]["released"], "program-terminal")
    print(HOST, policy, "tree probe OK", flush=True)


def warmup(case, model, concurrency=64):
    barrier = threading.Barrier(concurrency, timeout=60)

    def send(index):
        payload = dict(model=model, prompt=[1000 + index] * 32, temperature=0,
                       ignore_eos=True, max_tokens=16, stream=False)
        request = Request(URL + "/v1/completions", json.dumps(payload).encode(),
                          {"Content-Type": "application/json", eval_runtime.HEADER: "warmup-" + case.name})
        barrier.wait()
        with build_opener(ProxyHandler({})).open(request, timeout=600) as response:
            require(json.load(response)["usage"]["completion_tokens"] == 16, "warmup length")

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(send, range(concurrency)))


def previous_case():
    case = ROOT / f"w1-{HOST}-{ARMS[HOST][0]}"
    if not case.exists():
        return None
    require(not any((case / name).exists() for name in ("metrics-before.txt", "metrics-after.txt", "summary.json")),
            "existing measured results")
    require((case / "client.log").is_file() and "HFValidationError" in (case / "client.log").read_text(errors="replace"),
            "previous failure was not the tokenizer error")
    require(not out("docker", "ps", "-aq", "--filter", "label=qwen38.deepspec.run=" + str(case)),
            "previous container still present")
    return case


def archive_failure(group, model_identity):
    case = previous_case()
    if not case:
        return None
    old = read(case / "identity.json")
    require(old["method"] == ARMS[HOST][0] and old["policy"] == "pace"
            and old["image"] == IMAGE and old["trace"] == TRACE_SHA
            and old["revision"] == (ROOT / old["method"] / ".revision").read_text().strip()
            and old["placement"]["cards"] == group
            and all(model_identity.get(k) == v for k, v in old["model"].items()),
            "different engine, card group or model")
    archive = ROOT / "failed" / (case.name + "-" + str(time.time_ns()))
    archive.parent.mkdir(exist_ok=True)
    case.rename(archive)
    jit = archive / "jit"
    count = sum(f.is_file() for f in jit.rglob("*")) if jit.is_dir() else 0
    print(HOST, "previous logs", archive.name, "JIT files", count, flush=True)
    return jit if count else None


def run_one(wave, group, retry=False):
    method = ARMS[HOST][wave - 1]
    policy = "pace" if wave == 1 else "native"
    sp.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=ROOT, check=True)
    require(sha(TRACE) == TRACE_SHA, "trace")
    model, head, identity = assets()
    case = ROOT / f"w{wave}-{HOST}-{method}"
    with contextlib.ExitStack() as stack:
        locks = Path("/tmp/qwen38-tp4-deepspec-" + str(os.getuid()))
        locks.mkdir(exist_ok=True)
        campaign = newtpf_phase0.RUN if HOST == "node7" else B
        for path in [campaign / ".campaign.lock", *(locks / f"npu{i}.lock" for i in range(8)),
                     locks / "port19070.lock"]:
            fcntl.flock(stack.enter_context(path.open("a")), fcntl.LOCK_EX | fcntl.LOCK_NB)
        placement = topology()[group]
        require(placement["local_reclaimable_gib"] >= LOCAL_MIN_GIB,
                f"{group} local memory below {LOCAL_MIN_GIB} GiB")
        print(HOST, group, "NUMA", placement["mems"], "local GiB", placement["local_reclaimable_gib"],
              flush=True)
        eval_runtime.check_ports()
        eval_runtime.wait_bind(19070)
        jit = archive_failure(group, identity) if retry and wave == 1 else None
        case.mkdir(mode=0o700)
        save(case / "identity.json", dict(model=identity, placement=placement, policy=policy,
             reused_jit=str(jit) if jit else None,
             method=method, image=IMAGE, revision=(ROOT / method / ".revision").read_text().strip(), trace=TRACE_SHA))
        os.environ["BENCH_ENGINE_TOKEN"] = secrets.token_hex(32)
        server = sp.Popen(service_args(method, policy, case, model, head, placement, jit),
                          stdout=stack.enter_context((case / "server.log").open("w")), stderr=sp.STDOUT)
        name = "pace-" + case.name
        try:
            status = eval_runtime.ready(server, URL, 2100)
            check_config(status["config"], method, policy, runtime=True)
            connector = status["tp4"]["cache"]["connector"]
            require(connector["name"] == "lazy" and connector["capacity_bytes_per_rank"] == 64 << 30,
                    "Lazy Host KV capacity")
            limit = int(out("docker", "inspect", "-f", "{{.HostConfig.Memory}}", name))
            memory = out("docker", "exec", name, "sh", "-c",
                         "cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes")
            require(memory == "max" or int(memory) >= 384 << 30, "container cgroup memory")
            save(case / "memory.json", dict(docker_limit=limit, cgroup_limit=memory, host=placement))
            require(not limit or limit >= 384 << 30, "container RAM")
            protocol_probe(case, policy)
            warmup(case, status["config"]["served_model_name"])
            print(HOST, method, policy, "AgentX C64 3600s start", flush=True)
            with (case / "client.log").open("w") as log:
                sp.run(client_args(case, model, policy), stdout=log, stderr=sp.STDOUT, check=True)
            result = summarize(case, policy)
            save(case / "summary.json", result)
            print(HOST, method, policy, "window/overall", result["window"], result["overall"], flush=True)
            require(result["errors"][1] == result["host_errors"] == 0,
                    "errors during profiling")
        finally:
            if server.poll() is None:
                label = out("docker", "inspect", "-f", '{{index .Config.Labels "qwen38.deepspec.run"}}', name)
                require(label == str(case), "container label")
                out("docker", "stop", "-t", "90", name, timeout=120)
                server.wait(timeout=30)


def pair(action, wave, group=None, retry=False):
    require(HOST == "node7" and remote("hostname -s") == "node8", "coordinator")
    cmd = ["python3", "-B", "-u", str(ROOT / "pace_pair.py")]
    if action == "check":
        # Collect both hosts even if one fails so the operator only needs one pass.
        results = []
        for host in ARMS:
            try:
                if host == HOST:
                    result = check()
                else:
                    lines = remote(*cmd, "local-check", "2>&1 || true").splitlines()
                    if not lines or not lines[-1].startswith("["):
                        print(*lines[-2:], sep="\n", flush=True)
                        continue
                    print("\n".join(lines[:-1]))
                    result = json.loads(lines[-1])
                results.append(result)
            except (ValueError, OSError, sp.SubprocessError) as exc:
                print(host, type(exc).__name__, str(exc)[:150] if isinstance(exc, ValueError) else "检查日志")
        require(len(results) == 2, "CPU preflight incomplete")
        identity, adapter, local = results[0]
        require(results[1][:2] == [identity, adapter], "host assets differ")
        group = select_group([local, results[1][2]])
        print("两机配置、权重、轨迹和适配层核对通过", adapter, "选用", group, flush=True)
        return group
    if action == "report":
        for w in (1, 2):
            for host in ARMS:
                path = ROOT / f"w{w}-{host}-{ARMS[host][w-1]}" / "summary.json"
                raw = (path.read_text() if path.is_file() else "") if host == HOST else remote(
                    "test ! -f", str(path), "|| cat", str(path))
                print(path.parent.name, json.dumps(json.loads(raw)) if raw else "待汇总")
        return
    require(wave in (1, 2), "wave")
    require(verify_adapter() == "local", "unexpected adapter")
    require(out("git", "ls-remote", "https://github.com/wangzili121/Qwen3.8-27B.git",
                BRANCH).split()[0] == (ROOT / "orthrus/.revision").read_text().strip(),
            "Orthrus branch changed, recheck before launch")
    if retry and wave == 1:
        previous_case()
        remote(*cmd, "check-retry")
    else:
        require(not (ROOT / f"w{wave}-{HOST}-{ARMS[HOST][wave-1]}").exists(), "already running")
        require(not remote("test ! -e", str(ROOT / f"w{wave}-node8-{ARMS['node8'][wave-1]}"),
                           "|| echo busy"), "node8 already running")
    if wave == 2:
        require((ROOT / "w1-node7-mtp3/summary.json").is_file()
                and remote("test -f", str(ROOT / "w1-node8-orthrus/summary.json"),
                           "&& echo yes || true") == "yes", "wait for both PACE runs")
    if wave == 2:
        previous = read(ROOT / "w1-node7-mtp3/identity.json")["placement"]["cards"]
        require(group is None or group == previous, "card group changed")
        group = previous
    if group is None:
        group = pair("check", None)
    args = [*SSH, *cmd, "run", str(wave), "--group", group]
    if retry:
        args.append("--retry")
    with sp.Popen(args) as other:
        run_one(wave, group, retry)
        require(other.wait() == 0, "node8 failed")


def resume(retry=False):
    """Refresh only the coordinator and optional adapter in an existing staging area."""
    require(HOST == "node7" and remote("hostname -s") == "node8", "hosts")
    if retry:
        previous_case()
        require(not any(ROOT.glob("w2-node*")), "existing native run")
    else:
        require(not any(ROOT.glob("w[12]-node*")) and not remote("test ! -d", str(ROOT / "w1-node8-orthrus"),
                                                                 "|| echo busy"), "existing campaign")
    require((ROOT / "mtp3/.revision").read_text().strip() == MTP, "MTP3 revision")
    rev = (ROOT / "orthrus/.revision").read_text().strip()
    require(out("git", "ls-remote", "https://github.com/wangzili121/Qwen3.8-27B.git",
                BRANCH).split()[0] == rev, "Orthrus branch changed")
    manifest = ROOT / "SHA256SUMS"
    rows = manifest.read_text().splitlines()
    original = {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in rows}
    stage_tokenizer()
    updated = ("pace_pair.py", "pace_service.sh", "pace_bridge.py", "pace_client.py", "tokenizer_config.json")
    old = {k: v for k, v in original.items()
           if k not in updated and k != "pace_stress.py" and not k.startswith("adapter/")}
    require(all(sha(ROOT / k) == v for k, v in old.items()), "staged file mismatch")
    old.update({name: sha(ROOT / name) for name in updated})
    names = [*updated, "SHA256SUMS"]
    if verify_adapter() == "upstream":
        names.append("adapter")
        for path in sorted((ROOT / "adapter").rglob("*")):
            require(not path.is_symlink(), "adapter symlink")
            if path.is_file():
                old[str(path.relative_to(ROOT))] = sha(path)
    pending = manifest.with_suffix(".pending")
    pending.write_text("".join(f"{v}  {k}\n" for k, v in sorted(old.items())))
    pending.replace(manifest)
    copy_tree(ROOT, names)
    group = pair("check", None)
    if verify_adapter() == "upstream":
        print("STOP: upstream client requires its verified protocol records")
        return
    for wave in (1, 2):
        pair("wave", wave, group, retry=retry and wave == 1)
    pair("report", None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("sync", "check", "local-check", "check-retry", "run", "wave", "report", "resume"))
    parser.add_argument("wave", nargs="?", type=int, choices=[1, 2])
    parser.add_argument("--retry", action="store_true")
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--orthrus-rev", default=ORTH)
    args = parser.parse_args()
    require(HOST in ARMS, "wrong host")
    if args.action == "resume":
        with (ROOT / ".resume.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            resume(args.retry)
    elif args.action == "sync":
        sync(args.orthrus_rev)
    elif args.action == "local-check":
        print(json.dumps(check()))
    elif args.action == "check-retry":
        previous_case()
    elif args.action == "run":
        require(args.group in GROUPS, "missing selected quartet")
        run_one(args.wave, args.group, args.retry)
    else:
        pair(args.action, args.wave)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(HOST, type(exc).__name__, str(exc)[:230] if isinstance(exc, ValueError) else "检查本地日志",
              file=sys.stderr)
        sys.exit(1)
