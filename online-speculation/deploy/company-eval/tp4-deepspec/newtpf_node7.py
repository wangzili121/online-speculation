"""Node7 campaign preparation and Phase 1 orchestration."""
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

from eval_runtime import PORT, check_ports, wait_bind
import newtpf_phase0 as initial
import newtpf_plan as plan

ROOT = initial.RUN
HERE = Path(__file__).resolve().parent
STATE = initial.STATE
WORK = initial.WORK
MODEL = WORK.parent / "Qwen3.8-27B"
BLUEPRINT = WORK / ("serving-blueprint-" + initial.BLUEPRINT)
SOURCE_REPO = STATE / ("serving-" + initial.ORTHRUS)
SOURCE = SOURCE_REPO / "pypto-serving-qwen3.8-27B-tp4"
CANDIDATE = ROOT / "orth-serving"
LOCK_DIR = Path(os.environ.get("NPU_LOCK_DIR", "/tmp/qwen38-tp4-deepspec-" + str(os.getuid())))
read, require = initial.read, initial.require


def freeze(path, data):
    if path.exists():
        require(read(path) == json.loads(json.dumps(data)), "Changed input " + str(path))
    else:
        initial.write(path, data)


def blueprint():
    expected = read(HERE / "newtpf_blueprint.json")
    if not BLUEPRINT.exists():
        with tempfile.TemporaryDirectory(dir=WORK) as temp:
            target = Path(temp) / "blueprint"
            target.mkdir()
            repo = "https://github.com/co-agent-serving/serving-blueprint"
            url = "https://codeload.github.com/co-agent-serving/serving-blueprint/tar.gz/" + initial.BLUEPRINT
            archive = Path(temp) / "source.tar.gz"
            try:
                subprocess.run(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "10",
                                "--max-time", "90", url, "-o", str(archive)], check=True)
                with tarfile.open(archive) as files:
                    for name in expected:
                        member = files.getmember("serving-blueprint-" + initial.BLUEPRINT + "/" + name)
                        require(member.isfile(), "unexpected Blueprint file")
                        out = target / name
                        out.parent.mkdir(parents=True, exist_ok=True)
                        out.write_bytes(files.extractfile(member).read())
            except (subprocess.CalledProcessError, OSError, tarfile.TarError, KeyError):
                clone = Path(temp) / "checkout"
                subprocess.run(["git", "clone", "-q", "--depth", "1", "--single-branch", "-b", "main",
                                repo + ".git", str(clone)], check=True)
                require(initial.command("git", "-C", str(clone), "rev-parse", "HEAD") == initial.BLUEPRINT,
                        "unexpected Blueprint HEAD")
                for name in expected:
                    out = target / name
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(clone / name, out)
            verify_blueprint(target, expected)
            target.rename(BLUEPRINT)
    verify_blueprint(BLUEPRINT, expected)
    print("Blueprint", initial.BLUEPRINT[:7], len(expected), "files verified", flush=True)


def verify_blueprint(root, expected):
    for name, digest in expected.items():
        require(plan.sha256(root / name) == digest, "Blueprint mismatch " + name)


def verify_head(head, raw, expected_step=None):
    """Bind the TP2 export to the four TP4 inputs, including legacy receipts."""
    shards = raw["shards"]
    require(len(shards) == 4 and sorted(s["rank"] for s in shards) == list(range(4)),
            "Expected TP4 ranks 0–3")
    step = shards[0]["step"]
    require(type(step) is int and step >= 0 and all(s["step"] == step and s["block"] == 32
            and s["tp"] == 4 for s in shards), "Inconsistent TP4 checkpoint")
    inputs = {s["name"]: s["sha256"] for s in shards}
    require(len(inputs) == 4 and raw.get("input_rank_sha256", inputs) == inputs
            and raw.get("training_step", step) == step
            and (expected_step is None or expected_step == step), "TP4 identity mismatch")
    meta = read(head / "conversion.json")
    require(meta["training_step"] == step and meta["input_tp"] == 4
            and meta["input_rank_sha256"] == inputs, "Converted head mismatch")
    require(read(head / "manifest.json")["tp_size"] == 2
            and set(meta["rank_sha256"]) == {"rank0.safetensors", "rank1.safetensors"},
            "Expected both TP2 ranks")
    for name, digest in meta["rank_sha256"].items():
        require(plan.sha256(head / name) == digest, "Converted shard mismatch " + name)
    return meta


def stage(expected_step=None):
    receipt = read(ROOT / "manifest.json")
    require(receipt["host"] == "node7" and receipt["orthrus"] == initial.ORTHRUS and
            receipt["mtp3"] == initial.MTP3 and receipt["blueprint"] == initial.BLUEPRINT,
            "Phase 0 pins differ")
    raw = receipt["head"]
    step = raw["shards"][0]["step"]
    require(expected_step is None or expected_step == step, "Step identity mismatch")
    if not SOURCE_REPO.exists():
        with tempfile.TemporaryDirectory(dir=STATE) as temp:
            repo = Path(temp) / "clone"
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "-c", "http.version=HTTP/1.1",
                            "fetch", "--depth", "1", "https://github.com/wangzili121/Qwen3.8-27B.git",
                            initial.ORTHRUS], check=True)
            subprocess.run(["git", "-C", str(repo), "checkout", "-q", "--detach", initial.ORTHRUS], check=True)
            repo.rename(SOURCE_REPO)
    require(initial.command("git", "-C", str(SOURCE_REPO), "rev-parse", "HEAD") == initial.ORTHRUS,
            "wrong serving revision")
    subprocess.run(["git", "-C", str(SOURCE_REPO), "diff", "--quiet", "HEAD", "--", SOURCE.name], check=True)
    require(not initial.command("git", "-C", str(SOURCE_REPO), "ls-files", "-o", "--exclude-standard", "--",
                                SOURCE.name + "/serving", SOURCE.name + "/configs"), "untracked serving files")
    blueprint()
    freeze(ROOT / "workload-plan.json", plan.plan())
    image = receipt["head"]["image_id"]
    env = dict(os.environ, BENCH_STATE=str(STATE), PYPTO_IMAGE=image, HEAD_PT=str(initial.HEAD),
               MODEL_ROOT=str(MODEL), CORE_PR28="1", CORE_ULTIMATE="1", AGENTX_FIFO_COMPARE="1",
               CORE_ULTIMATE_REV=initial.ORTHRUS, BENCH_PYTHON="python3")
    subprocess.run(["bash", "setup.sh", "--check-runtime", image], env=env, cwd=HERE, check=True)
    args = ["bash", "prepare-head.sh", "--head-dir", str(initial.HEAD), "--step", str(step)]
    head = Path(subprocess.check_output(args, env=env, cwd=HERE, text=True).strip())
    meta = verify_head(head, raw, expected_step)
    freeze(ROOT / "head-conversion.json", meta)
    if not CANDIDATE.exists():
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            service = Path(temp) / "orth-serving"
            shutil.copytree(SOURCE, service, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            for script in ("ultimate-compat.py", "agentx-scheduler-metrics.py"):
                subprocess.run([sys.executable, "-B", script, str(service)], cwd=HERE,
                               env=dict(env, AGENTX_SEALED="1"), check=True)
            service.rename(CANDIDATE)
    freeze(ROOT / "service-identity.json", dict(source=initial.ORTHRUS,
           head=str(head), image=image, training_step=step, input_rank_sha256=meta["input_rank_sha256"],
           compatibility={name: plan.sha256(HERE / name)
           for name in ("ultimate-compat.py", "agentx-scheduler-metrics.py")},
           files={str(f.relative_to(CANDIDATE)): plan.sha256(f) for f in sorted(CANDIDATE.rglob("*")) if f.is_file()}))
    print("Step", step, "ready", head, flush=True)
    return head, image


def fixture(suite, receipt_root=None):
    from importlib import import_module
    validate = import_module("ultimate-fixtures").validate
    file = WORK / "ultimate-fixtures" / (suite + ".json")
    if not file.exists():
        pointer, suffix = {
            "deepspec": ("latest-pr28-new-head.txt", "deepspec/weak-low/deepspec-full/c1-4-8/fixture.json"),
            "longswe": ("latest-pr28-remaining.txt", "longswe/full64-c4-8/longswe-full-w16/c4-8/fixture.json"),
        }[suite]
        old_path = Path((initial.BACKUP / pointer).read_text().strip())
        file = initial.BACKUP / old_path.relative_to(initial.RESULTS) / suffix
    require(file.is_file(), "missing frozen prompts " + str(file))
    model_files = validate(suite, file)
    for name, digest in model_files.items():
        require(plan.sha256(MODEL / name) == digest, "fixture model mismatch " + name)
    freeze((receipt_root or ROOT) / (suite + "-fixture-receipt.json"), dict(sha256=plan.sha256(file), path=str(file)))
    return file


def aisbench():
    # Inventory only. A complete split needs an existing scored run proving its time budget.
    binary = shutil.which("ais_bench") or shutil.which("aisbench")
    candidates = []
    for base in (WORK, WORK.parent, Path("/opt")):
        for path in base.glob("*/bin/ais_bench"):
            if path.is_file():
                candidates.append(str(path))
        for path in base.glob("*/*/bin/ais_bench"):
            if path.is_file():
                candidates.append(str(path))
    if binary:
        candidates.append(binary)
    status = "no existing CLI found" if not candidates else "no verified full-split runtime within 1200 seconds"
    freeze(ROOT / "aisbench-inventory.json", dict(executables=sorted(set(candidates)),
           status="skipped", reason=status, max_seconds=1200))
    print("AISBench", status, sorted(set(candidates))[:2], flush=True)


def group(group_name, head, image, fixture_path, stage_dir, *, articles=None, behavior=False):
    night = articles and articles.get("night")
    mtp = articles and (articles["arm"] == "mtp3" if night else group_name == "0123")
    cards = plan.GROUPS[group_name]
    long = group_name == "4567" or articles is not None
    directory = stage_dir / group_name
    directory.mkdir()
    cpus = initial.command(sys.executable, "-B", str(HERE / "cpu_layout.py"), group_name)
    port = PORT[group_name]
    hccl = 42000 if group_name == "4567" else 41000
    check_ports()
    locks = []
    LOCK_DIR.mkdir(exist_ok=True)
    for label in [*("npu" + str(c) for c in cards), "port" + str(port)]:
        f = (LOCK_DIR / (label + ".lock")).open("a")
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(f)
    wait_bind(port)
    for name in ("tmp", "jit", "ascend-log"):
        (directory / name).mkdir()
    if behavior and (ROOT / "phase1/4567/jit").is_dir():
        # Never write into the original precision run. Reuse only its compiler cache.
        subprocess.run(["cp", "-a", "--reflink=auto", str(ROOT / "phase1/4567/jit") + "/.",
                        str(directory / "jit")], check=True, timeout=90)
    task = "articles" if articles else "behavior" if behavior else "p1"
    step = read(head / "conversion.json")["training_step"]
    name = f"newtpf{step}-{task}-{group_name}-{os.getpid()}"
    # The official ServiceProcess waits for the whole process group. Docker's
    # init reaps orphaned workers before that check, including after uvicorn exits.
    options = ["docker", "run", "--rm", "--init", "--pull=never", "--runtime=runc", "--network=host",
               "--shm-size=96g", "--cpuset-cpus", cpus, "--name", name,
               "--label", "qwen38.deepspec.run=" + str(directory)]
    for device in ("davinci_manager", "devmm_svm", "hisi_hdc"):
        options.extend(["--device", "/dev/" + device])
    for logical, physical in enumerate(cards):
        options.extend(["--device", "/dev/davinci%d:/dev/davinci%d" % (physical, logical)])
    for path in ("/usr/local/Ascend/driver", "/usr/local/dcmi", "/etc/ascend_install.info"):
        if Path(path).exists():
            options.extend(["-v", path + ":" + path + ":ro"])
    # PyPTO creates build_output in the service cwd, including on JIT cache hits.
    # Confine it to per-group copies, never the pinned source or the shared candidate.
    sources = ((SOURCE, "source"), (CANDIDATE, "candidate"))
    if articles:
        sources = ((articles["mtp3"], "source"),) if mtp else ((CANDIDATE, "candidate"),)
    for src, dest in sources:
        private = directory / dest
        shutil.copytree(src, private, ignore=shutil.ignore_patterns(
            "build_output", "__pycache__", "*.pyc", ".git"))
        options.extend(["-v", str(private) + ":/" + dest + ":rw"])
    mounts = [(HERE.parent / "device_probe.py", "/device_probe.py"), (head, "/head"),
              (MODEL, "/models/qwen"), (HERE, "/eval"), (BLUEPRINT, "/blueprint")]
    if articles:
        mounts.extend([(articles["client"], "/client"), (articles["input"], "/input")])
        if night and articles.get("frozen"):
            mounts.append((articles["frozen"], "/frozen.jsonl"))
    elif behavior:
        mounts.append((ROOT / "phase1", "/prior"))
    else:
        mounts.append((fixture_path, "/fixture.json"))
    for src, dest in mounts:
        options.extend(["-v", str(src) + ":" + dest + ":ro"])
    options.extend(["-v", str(directory) + ":/work", "-w", "/work"])
    if night and articles.get("jit"):
        jit = articles["jit"]
        jit.mkdir(parents=True, exist_ok=True)
        options.extend(["-v", str(jit) + ":/work/jit:rw"])
    env = dict(PYTHON="/opt/orthrus-runtime/bin/python", PYTHONDONTWRITEBYTECODE="1",
               TORCH_DEVICE_BACKEND_AUTOLOAD="0", OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PYPTO_CACHE="1", PYPTO_CACHE_DIR="/work/jit",
               PYPTO_RUNTIME_LOG="warn", SIMPLER_HOST_STRACE_ENABLE="0", TP4_HOST_PROFILE="0",
               ASCEND_PROCESS_LOG_PATH="/work/ascend-log", ASCEND_GLOBAL_LOG_LEVEL="3",
               SOURCE_REV=initial.ORTHRUS, TMPDIR="/work/tmp", HOME="/work",
               TP4_PAGED_HISTORY_NZ="1", TP4_ORTHRUS_COMPACT_HEAP=str(int(long)),
               TP4_ORTHRUS_SHARDED_EMBEDDING=str(int(long)), TP4_ORTHRUS_RESERVE_PREFILL="0",
               TP4_ORTHRUS_HOST_PREFIX_MIRROR="0", ORTHRUS_DYNAMIC_BLOCK="1",
               ORTHRUS_ENTROPY_WAVE_PACKING="1", TP4_ORTHRUS_SCHEDULE_MODE="mtp_parity",
               TP4_ORTHRUS_DECODE_QUOTA_MIN="0.40", HCCL_IF_BASE_PORT=str(hccl),
               HCCL_HOST_SOCKET_PORT_RANGE="%d-%d" % (hccl, hccl+99),
               HCCL_NPU_SOCKET_PORT_RANGE="%d-%d" % (hccl+100, hccl+199),
               NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    if articles:
        env.update(CORE_PR27="1", CORE_PR28="1", LLM_API_KEY="local", LLM_MODEL="qwen38-tp4",
                   LLM_MODEL_NAME="qwen38-tp4", LLM_BASE_URL="http://127.0.0.1:%d/v1" % port,
                   LLM_TEMPERATURE="0", ARTICLE_CHUNK_SIZE="12000")
        if night:
            if articles["job"] == "C64":
                env["NIGHT_C64"] = "1"
            env.update(ARTICLE_JOB=articles["job"], ARTICLE_ARM=articles["arm"], SOURCE_REV=articles["revision"])
        if mtp:
            import native_mtp
            env.update(SOURCE_REV=initial.MTP3)
            env.update({k: str(v) for k,v in native_mtp.flags(32, 4096).items()})
            for k in list(env):
                if k.startswith(("ORTHRUS_", "TP4_ORTHRUS_")):
                    del env[k]
    clean_rev = (articles.get("clean_rev") if articles else os.getenv("NIGHT_CLEAN_REV"))
    if not mtp and (clean_rev or os.getenv("CLEAN_V2") == "1"):
        import clean_v2

        clean_v2.use_defaults(env)
        if clean_rev:
            env["SOURCE_REV"] = clean_rev
    for key, value in env.items():
        options.extend(["-e", key + "=" + value])
    program = "newtpf_articles.py" if articles else "newtpf_phase1.py"
    if night:
        program = "article_night.py"
    if behavior:
        program = "newtpf_behavior.py"
    options.extend(["--entrypoint", "/bin/bash", image, "-ec",
                    'source /opt/runtime-env.sh; unset ASCEND_RT_VISIBLE_DEVICES PYPTO_SERVICE_TRACE_FILE TP4_MTP_PREFILL_PRESSURE TP4_HOST_PROFILE PYPTO_PROG_BUILD_DIR; '
                    'export PYTHONPATH="/blueprint:$PYTHONPATH"; "$PYTHON" -B /device_probe.py 0 1 2 3; exec "$PYTHON" -B "/eval/$1" "$2"',
                    "_", program, group_name])
    freeze(directory / "launch.json", dict(group=group_name, cards=cards, cpus=cpus, argv=options))
    with (directory / "driver.log").open("w") as stream:
        result = subprocess.run(options, stdout=stream, stderr=subprocess.STDOUT)
    print(group_name, "returncode", result.returncode, flush=True)
    for handle in locks:
        handle.close()
    return result.returncode


def progress():
    directory = ROOT / "phase1"
    print("Phase 1", "PASS" if (directory / "pass.json").exists() else "未通过或进行中")
    log = ROOT / "phase1-driver.log"
    if log.exists():
        lines = log.read_text(errors="replace").splitlines()
        for line in lines[-3:]:
            print(line[:180])
    for group in plan.GROUPS:
        base = directory / group
        if not base.exists():
            continue
        log = base / "driver.log"
        if log.exists():
            lines = log.read_text(errors="replace").splitlines()
            print(group, " | ".join(lines[-2:])[:200])
        if (base / "greedy.json").exists():
            result = read(base / "greedy.json")
            print(group, "tokens", result["tokens"], "不一致", len(result["mismatches"]),
                  "文本异常", len(result["text_errors"]))
        for name in ("static", "runtime"):
            report = base / (name + ".json")
            if report.exists():
                result = read(report)
                errors = [item["id"] for item in result["checks"] if item["status"] != "passed"]
                print(name, result["status"], len(result["checks"]) - len(errors), "/", len(result["checks"]),
                      " ".join(errors)[:120])
        for name in ("serving-validation", "orth", "ar"):
            service = base / (name + ".log")
            if service.exists():
                with service.open("rb") as stream:
                    stream.seek(max(0, service.stat().st_size - 4096))
                    tail = stream.read().decode(errors="replace").splitlines()
                if tail:
                    print(group, name, tail[-1][:170])
                break
    ais = ROOT / "aisbench-inventory.json"
    if ais.exists():
        print("AISBench", read(ais)["reason"])


def run_phase1(head, image):
    directory = ROOT / "phase1"
    fixtures = {"0123": fixture("deepspec"), "4567": fixture("longswe")}
    directory.mkdir()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(group, g, head, image, fixtures[g], directory) for g in plan.GROUPS]
        results = [job.result() for job in tasks]
    initial.idle()
    require(results == [0, 0], "Phase 1 failed or incomplete. See group logs.")


def main():
    require(initial.command("hostname", "-s") == "node7", "node7 only")
    with (ROOT / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initial.idle()
        head, image = stage()
        aisbench()
        directory = ROOT / "phase1"
        if directory.exists():
            require(not (directory / "pass.json").exists(), "Phase 1 already passed")
            directory.rename(ROOT / ("phase1-incomplete-" + str(os.stat(directory).st_mtime_ns)))
        run_phase1(head, image)
        freeze(directory / "pass.json", dict(phase=1, status="PASS",
                 step=read(head / "conversion.json")["training_step"]))
        print("Phase 1 PASS", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["progress"]:
        progress()
    else:
        main()
