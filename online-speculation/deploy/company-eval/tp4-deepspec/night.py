"""Node7 supervisor. Only exact campaign labels are eligible for cleanup."""

import concurrent.futures as futures
import contextlib
import fcntl
import errno
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess as sp
import sys
import tempfile
import time
import traceback
from pathlib import Path
from urllib.request import build_opener, ProxyHandler

import newtpf_node7 as n
from newtpf_phase0 import require, read
from newtpf_plan import plan, sha256

R, HERE = n.ROOT, n.HERE
BASE = R / "night"
PH = R / "phase1"
PLAN = plan()
GROUPS = ("0123", "4567")
AIP = n.STATE / "aiperf"
CLIENT_IMAGE = "sha256:d5492ecfdb3071ff2d4bae3f849245014c54b63035d9eefb35243869461ddae1"
PY = [sys.executable, "-B", "-u", str(HERE / "night.py")]
COMMON = dict(
    CORE_PR27="1",
    CORE_PR28="1",
    CORE_MTP_BACKEND="pypto",
    NO_PROXY="127.0.0.1,localhost",
    no_proxy="127.0.0.1,localhost",
)
LABEL = "newtpf.overnight="
PORT = {"0123": 18070, "4567": 19070}


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(".tmp-" + path.name + str(time.time_ns()))
    temp.write_text(json.dumps(obj, ensure_ascii=False, default=str))
    temp.replace(path)


def record(stage, group, name, status, **fields):
    row = dict(
        stage=stage, group=group, name=name, status=status, ts=time.time(), **fields
    )
    with (R / "summary.jsonl").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        f.flush()
    print(
        time.strftime("%T"),
        stage,
        group,
        name,
        status,
        fields.get("error", ""),
        flush=True,
    )


def brief(e):
    traceback.print_exc()
    return (type(e).__name__ + " " + str(e))[:240]


def cmd(*args, seconds=25):
    return sp.check_output(list(map(str, args)), timeout=seconds, text=True).strip()


def wait_idle(group, seconds=60):
    until = time.monotonic() + seconds
    while True:
        info = cmd("npu-smi", "info")
        if all(
            re.search(r"No running processes found in NPU " + i + r"\b", info)
            for i in group
        ):
            return
        require(time.monotonic() < until, "NPU still occupied " + group)
        time.sleep(3)


def cleanup(group, previous=False):
    labels = [LABEL + str(BASE / group)]
    if previous:
        labels += [
            "qwen38.deepspec.run=" + str(p / group) for p in (PH, PH / "separate")
        ]
    for label in labels:
        query = ["docker", "ps", "-aq", "--filter", "label=" + label]
        ids = cmd(*query).split()
        if ids:
            sp.run(["docker", "rm", "-f", *ids], timeout=50)
            require(not cmd(*query), "container remains " + label)
    wait_idle(group)


@contextlib.contextmanager
def lock(path, seconds=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        end = time.monotonic() + seconds
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= end:
                    raise
                time.sleep(2)
        yield


def check_ports():
    path = Path("/proc/sys/net/ipv4/ip_local_port_range")
    if path.is_file():
        low = int(path.read_text().split()[0])
        require(
            max(PORT.values()) < low,
            f"HTTP ports {PORT} must be below ip_local_port_range {low}",
        )


@contextlib.contextmanager
def reserve(g, *, bind=True):
    with contextlib.ExitStack() as stack:
        for i in g:
            stack.enter_context(lock(n.LOCK_DIR / ("npu" + i + ".lock"), 10))
        wait_idle(g)
        if bind:
            check_ports()
            port = PORT[g]
            stack.enter_context(lock(n.LOCK_DIR / f"port{port}.lock", 10))
            until = time.monotonic() + 75
            while True:
                try:
                    with socket.socket() as sock:
                        sock.bind(("127.0.0.1", port))
                        sock.listen(1)
                    break
                except OSError as exc:
                    left = until - time.monotonic()
                    if exc.errno != errno.EADDRINUSE or left <= 0:
                        raise
                    time.sleep(min(3, left))
            print(f"HTTP {g} 127.0.0.1:{port}", flush=True)
        yield


def run_child(args, seconds, logfile):
    with logfile.open("a") as log:
        proc = sp.Popen(args, start_new_session=True, stdout=log, stderr=sp.STDOUT)
        try:
            return proc.wait(timeout=seconds)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
                time.sleep(1)
                proc.poll()
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=8)


def preflight():
    manifest = read(R / "manifest.json")
    require(
        manifest["host"] == "node7"
        and all(manifest[k] == PLAN[k] for k in ("orthrus", "mtp3", "blueprint")),
        "revision mismatch",
    )
    shards = manifest["head"]["shards"]
    require(tuple(x["sha256"] for x in shards) == n.SHARDS, "Step500 SHA manifest")
    for x in shards:
        require(
            x["step"] == 500
            and x["block"] == 32
            and sha256(n.initial.HEAD / x["name"]) == x["sha256"],
            "bad weight",
        )
    info = read(R / "service-identity.json")
    require(
        info["image"] == manifest["head"]["image_id"]
        and cmd("docker", "image", "inspect", "--format", "{{.Id}}", info["image"])
        == info["image"],
        "image mismatch",
    )
    head = Path(info["head"])
    meta = read(head / "conversion.json")
    require(
        info["source"] == PLAN["orthrus"]
        and meta["training_step"] == 500
        and meta["input_rank_sha256"] == {x["name"]: x["sha256"] for x in shards},
        "converted head",
    )
    for folder, files in ((head, meta["rank_sha256"]), (n.CANDIDATE, info["files"])):
        for file, digest in files.items():
            require(sha256(folder / file) == digest, "identity changed " + file)
    for g, total in zip(GROUPS, (256, 128)):
        a = read(PH / g / "greedy.json")
        require(
            a["tokens"] == total and not a["mismatches"] and not a["text_errors"],
            "greedy evidence " + g,
        )
    save(BASE / "matrix.json", PLAN)


def separate():
    n.verify_blueprint(n.BLUEPRINT, read(HERE / "newtpf_blueprint.json"))
    prior = PH / "4567/runtime.json"
    if prior.exists() and read(prior)["status"] == "passed":
        return
    # The container verifies the saved evidence hashes directly, even after a timeout.
    info = read(R / "service-identity.json")
    dest = PH / "separate"
    if dest.exists():
        dest.rename(PH / ("separate-prior-" + str(time.time_ns())))
    dest.mkdir()
    require(
        n.group("4567", Path(info["head"]), info["image"], None, dest, behavior=True)
        == 0,
        "separate runtime failed",
    )
    require(read(dest / "4567/runtime.json")["status"] == "passed", "partial")


def template(g):
    a = read(PH / g / "launch.json")
    require(
        a["cards"] == PLAN["groups"][g] and "--init" in a["argv"],
        "invalid phase1 docker template",
    )
    return a


def env_for(profile, arm):
    env = dict(COMMON)
    if arm == "mtp3":
        env.update(PLAN["mtp3_flags"][profile], SOURCE_REV=PLAN["mtp3"])
    else:
        env.update(
            PLAN["orth_flags"],
            SOURCE_REV=PLAN["orthrus"],
            TP4_ORTHRUS_DECODE_QUOTA_MIN="0.40",
            TP4_ORTHRUS_SCHEDULE_MODE=(
                "strict_fifo" if arm.endswith("strict_fifo") else "mtp_parity"
            ),
        )
        if profile == "short":
            env.update(TP4_ORTHRUS_COMPACT_HEAP=0, TP4_ORTHRUS_SHARDED_EMBEDDING=0)
    return env


def options(g, profile, arm, folder, image, argv):
    a = argv[: argv.index("--entrypoint")]
    out = a[: a.index("--name")] + [
        "--name",
        "nt500-" + g + "-" + folder.name,
        "--label",
        LABEL + str(BASE / g),
    ]
    env = {}
    for i in range(a.index("--label") + 2, len(a), 2):
        flag, val = a[i : i + 2]
        if flag == "-e":
            k, v = val.split("=", 1)
            if not k.startswith(("TP4_", "ORTHRUS_")):
                env[k] = v
        elif flag == "-v" and val.split(":")[1] in (
            "/work",
            "/source",
            "/candidate",
            "/fixture.json",
            "/eval",
            "/device_probe.py",
        ):
            continue
        else:
            out.extend([flag, val])
    env.update(env_for(profile, arm))
    for k, v in env.items():
        out.extend(["-e", f"{k}={v}"])
    shell = (
        "source /opt/runtime-env.sh; unset ASCEND_RT_VISIBLE_DEVICES PYPTO_SERVICE_TRACE_FILE "
        'TP4_MTP_PREFILL_PRESSURE TP4_HOST_PROFILE PYPTO_PROG_BUILD_DIR; export PYTHONPATH="/blueprint:$PYTHONPATH"; '
        'exec "$PYTHON" -B /eval/night_client.py server "$@"'
    )
    return out + [
        "-v",
        str(HERE) + ":/eval:ro",
        "-v",
        str(folder) + ":/work:rw",
        "--entrypoint",
        "/bin/bash",
        image,
        "-ec",
        shell,
        "_",
        str(PORT[g]),
        profile,
        arm,
    ]


def get(url):
    with build_opener(ProxyHandler({})).open(url, timeout=6) as f:
        return json.load(f)


def boot(g, profile, arm, folder):
    import newtpf_articles
    import native_mtp

    src = n.CANDIDATE
    if arm == "mtp3":
        with lock(BASE / "mtp3-source.lock", 300):
            src = newtpf_articles.mtp3_source()
    cache = BASE / g / ("jit-" + profile + "-" + ("mtp3" if arm == "mtp3" else "orth"))
    cache.mkdir(exist_ok=True)
    for sub in ("jit", "tmp", "ascend-log"):
        (folder / sub).mkdir()
    shutil.copytree(
        src,
        folder / "service",
        ignore=shutil.ignore_patterns(".git", "build_output", "__pycache__", "*.pyc"),
    )
    info = read(R / "service-identity.json")
    args = options(g, profile, arm, folder, info["image"], template(g)["argv"])
    args[args.index("--entrypoint") : args.index("--entrypoint")] = [
        "-v",
        str(cache) + ":/work/jit:rw",
    ]
    save(folder / "launch.json", args)
    url = "http://127.0.0.1:" + str(PORT[g])
    with (folder / "server.log").open("w") as log:
        proc = sp.Popen(args, stdout=log, stderr=sp.STDOUT)
    until = time.monotonic() + 2400
    while True:
        require(proc.poll() is None, "startup failed " + str(folder / "server.log"))
        require(time.monotonic() < until, "startup timeout")
        try:
            if get(url + "/health").get("status") == "ready":
                m = get(url + "/metrics")
                break
        except (OSError, ValueError, http.client.HTTPException):
            pass
        time.sleep(5)
    save(folder / "ready.json", m)
    if arm == "mtp3":
        native_mtp.counters(m)
    else:
        s = m["tp4"]["speculative"]
        require(
            s["dynamic_width"]["widths"] == [4, 8, 16] and s["entropy_wave_packing"],
            "dynamic width",
        )
        if profile == "long":
            require(
                s["effective_prefix_entries"] == 64
                and not s["host_prefix_mirror_active"],
                "prefix state",
            )
            require(
                m["scheduler"]["max_admission_overtakes"]
                == (0 if arm.endswith("fifo") else 2),
                "scheduler",
            )
            require(
                abs(float(m["scheduler"]["decode_quota_min"]) - 0.4) < 1e-6, "quota"
            )
    return proc, args[args.index("--name") + 1], url


def refs():
    # Transfer only the immutable length vectors, never benchmark numbers.
    remote = """import glob,json
for p in glob.glob('/workspace/models/wangzili/orthrus-eval-work/results/tp4-static-8688d83.dvuOmA/*/*/*/*/mtp3-natural/*/reference.json'):
 d=json.load(open(p)); h=d['provenance']
 if h['arm']=='mtp3' and h['launch'].startswith('27b5d34') and h['output_policy']=='natural':
  print(json.dumps([h['dataset'],h['fixture_sha256'],[[r['id'],r['prompt_tokens'],r['completion_tokens']] for r in d['requests']]]))"""
    result = sp.run(
        [
            "ssh",
            "-oBatchMode=yes",
            "-oConnectTimeout=6",
            "-oStrictHostKeyChecking=yes",
            "root@7.150.0.37",
            "python3 -B -",
        ],
        input=remote,
        text=True,
        capture_output=True,
        timeout=40,
        check=True,
    )
    require(result.stdout.strip(), "No archived lengths found")
    for line in result.stdout.splitlines():
        dataset, digest, rows = json.loads(line)
        require(dataset in {x["dataset"] for x in PLAN["static"]}, "unknown dataset")
        save(
            BASE / "references" / (dataset + ".json"),
            dict(digest=digest, rows=rows, origin="frozen"),
        )


def fixture(suite):
    if suite != "speed":
        return n.fixture(suite)
    path = n.WORK / "ultimate-fixtures/speed.json"
    if not path.exists():
        path = (
            n.initial.BACKUP
            / Path(
                (n.initial.BACKUP / "latest-pr28-new-head.txt").read_text().strip()
            ).name
            / "speed/high-32k-c4-8/speed-full-w16/c4-8/fixture.json"
        )
    from importlib import import_module

    for name, h in import_module("ultimate-fixtures").validate(suite, path).items():
        require(sha256(n.MODEL / name) == h, "speed fixture mismatch")
    return path


def run_static(g, arm, x, server, folder, name, url, fixtures):
    suite, ds = x["suite"], x["dataset"]
    if suite not in fixtures:
        with lock(BASE / (suite + ".lock"), 120):
            f = fixture(suite)
            fixtures[suite] = (read(f), sha256(f))
    data, digest = fixtures[suite]
    rows = data["rows"][ds]
    ref = BASE / "lengths" / (ds + ".json")

    def measure(dest, inputs, c):
        dest.mkdir(exist_ok=True)
        save(
            dest / "case.json",
            dict(
                rows=inputs,
                arm=arm,
                url=url,
                max_tokens=data["max_tokens"],
                eos=data["eos"],
                concurrency=c,
            ),
        )
        path = "/work/" + str(dest.relative_to(server))
        with (dest / "client.log").open("w") as log:
            sp.run(
                [
                    "docker",
                    "exec",
                    name,
                    "/opt/orthrus-runtime/bin/python",
                    "-B",
                    "/eval/night_client.py",
                    "static",
                    path,
                ],
                stdout=log,
                stderr=sp.STDOUT,
                check=True,
                timeout=2700,
            )
        return read(dest / "output.json")

    with lock(ref.with_suffix(".lock"), 2800):
        if not ref.exists():
            original = BASE / "references" / ref.name
            if original.exists():
                item = read(original)
            else:
                require(arm == "mtp3", "MTP3 reference missing")
                c = max(z["concurrency"] for z in PLAN["static"] if z["dataset"] == ds)
                record(3, g, "length/" + ds, "running")
                try:
                    natural = measure(folder / "natural", rows, c)["requests"]
                    item = dict(
                        digest=digest,
                        origin="node7-refrozen",
                        rows=[
                            [r["id"], r["prompt_tokens"], r["completion_tokens"]]
                            for r in natural
                        ],
                    )
                    record(3, g, "length/" + ds, "passed")
                except Exception as e:
                    record(3, g, "length/" + ds, "failed", error=brief(e))
                    raise
            require(
                item["digest"] == digest
                and [[r["id"], len(r["tokens"])] for r in rows]
                == [r[:2] for r in item["rows"]]
                and all(
                    type(r[2]) is int and 0 < r[2] <= data["max_tokens"]
                    for r in item["rows"]
                ),
                "invalid length reference",
            )
            save(ref, item)
    vector = read(ref)
    require(vector["digest"] == digest, "fixture changed")
    inputs = [dict(r, fixed_output_tokens=v[2]) for r, v in zip(rows, vector["rows"])]
    result = measure(folder, inputs, x["concurrency"])
    return dict(
        result["summary"],
        lengths=sha256(ref),
        origin=vector["origin"],
        output_len_diff=0,
    )


def client_args(g, arm, url, folder, duration, client, cpus):
    env = dict(
        COMMON,
        HOME="/tmp",
        PYTHONPATH="",
        PYTHONNOUSERSITE=1,
        HF_HUB_OFFLINE=1,
        HF_DATASETS_OFFLINE=1,
        HF_HOME=AIP,
        HF_HUB_CACHE=AIP / "hub",
        AGENTX_DURATION_SECONDS=duration or 1800,
        AGENTX_LIGHT_CAPTURE=1,
        AGENTX_FIXED32=0,
        AGENTX_PROBE=0,
        AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800,
        AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800,
        AIPERF_DATASET_MMAP_CACHE_DIR=AIP / ("mmap-night-" + g),
    )
    args = [
        "docker",
        "run",
        "--init",
        "--rm",
        "--pull=never",
        "--network=host",
        "--cpuset-cpus",
        cpus,
        "--label",
        LABEL + str(BASE / g),
        "--entrypoint",
        str(client / "bin/python"),
    ]
    for k, v in env.items():
        args.extend(["-e", f"{k}={v}"])
    for d, perm in ((AIP, "rw"), (HERE, "ro"), (folder, "rw")):
        args.extend(["-v", f"{d}:{d}:{perm}"])
    args.extend([CLIENT_IMAGE, "-B"])
    exe = str(client / "bin/aiperf")
    if duration:
        return args + [
            str(HERE / "blueprint-agentx.py"),
            "--aiperf",
            exe,
            "--url",
            url,
            "--out",
            str(folder / "out"),
            "--trace",
            str(AIP / "trace-weka-256k.json"),
            "--concurrency",
            "32",
            "--deployment",
            str(folder / "deployment.json"),
        ]
    return args + [str(HERE / "night_client.py"), "fixed", str(folder), exe, url]


def run_profile(g, arm, x, folder, url):
    duration = x.get("duration_s")
    role = "mtp3" if arm == "mtp3" else "orthrus"
    client = Path((AIP / "client-pr28").read_text().strip())
    require(
        (client / ".ready").is_file() and (client / "bin/aiperf").is_file(),
        "missing AIPerf 0.13 client",
    )
    args = client_args(g, arm, url, folder, duration, client, template(g)["cpus"])
    save(
        folder / "deployment.json",
        dict(
            arm=role,
            max_active=32,
            cards=g,
            profile=x["profile"],
            env=env_for("long", arm),
        ),
    )
    save(folder / "case.json", x.get("case", x))
    save(folder / "client-argv.json", args)
    p = folder / "out" / ("c32" if duration else x["name"])
    sampler = None
    with (folder / "console.log").open("w") as log:
        try:
            if duration:
                sampler = sp.Popen(
                    [
                        sys.executable,
                        "-B",
                        str(HERE / "agentx_capture.py"),
                        str(p),
                        url,
                        ",".join(g),
                        shutil.which("npu-smi"),
                    ],
                    stdout=log,
                    stderr=sp.STDOUT,
                )
            rc = sp.run(
                args,
                timeout=(duration + 3900 if duration else 21600),
                stdout=log,
                stderr=sp.STDOUT,
            ).returncode
        finally:
            if sampler:
                sampler.terminate()
                try:
                    sampler.wait(timeout=8)
                except sp.TimeoutExpired:
                    sampler.kill()
                    sampler.wait(timeout=5)
    v = read(p / "validation.json")
    require(
        rc == 0
        and (
            v.get("valid") is True and v.get("submission_valid") is True
            if duration
            else v["passed"]
        ),
        "client validation failed " + str(p),
    )
    d = read(p / "aiperf/profile_export_aiperf.json")
    require(not d.get("error_request_count", {}).get("avg"), "client request errors")
    result = dict(
        tok_s=d["output_token_throughput"]["avg"],
        ttft=d.get("time_to_first_token"),
        tpot=d.get("inter_token_latency"),
        peak=v.get("peak_hbm_gib"),
        directory=str(p),
    )
    if duration:
        require("--unsafe-override" not in read(p / "command.json"), "unsafe AgentX")
        import native_mtp

        b, e = [read(p / ("metrics-" + k + ".txt")) for k in ("before", "after")]

        def counters(m):
            return native_mtp.counters(m) if role == "mtp3" else m["tp4"]["speculative"]

        a, z = counters(b), counters(e)
        rounds = z["rounds"] - a["rounds"]
        result.update(accepted=(z["accepted"] - a["accepted"]) / rounds, valid=True)
        cb, ce = b["tp4"]["cache"], e["tp4"]["cache"]
        result["cache_delta"] = {
            k: ce[k] - cb[k]
            for k in (
                "prefix_cache_hits_tokens",
                "prefix_cache_queries_tokens",
                "host_snapshot_spills",
                "host_snapshot_restores",
                "decode_grant_stalls",
            )
            if k in cb and k in ce
        }
        if role == "orthrus":
            require(
                not any(
                    result["cache_delta"].get(k)
                    for k in ("host_snapshot_spills", "host_snapshot_restores")
                ),
                "host mirror copies",
            )
        require(
            all(
                z.get(k, 0) == a.get(k, 0)
                for k in (
                    "capacity_fallbacks",
                    "nonfinite_fallbacks",
                    "target_replay_mismatches",
                )
            ),
            "fallback",
        )
    return result


def paired(g, x):
    return [BASE / g / "done" / arm / (x["name"] + ".json") for arm in x["arms"]]


def compare(g, x):
    directory = BASE / g / "comparison" / x["name"]
    m, o = [read(path) for path in paired(g, x)]
    save(
        directory / "input.json",
        dict(
            case=x["case"],
            mtp3=read(Path(m["directory"]) / "validation.json")["metrics"],
            orthrus=read(Path(o["directory"]) / "validation.json")["metrics"],
        ),
    )
    save(directory / "case.json", x["case"])
    args = [
        "docker",
        "run",
        "--init",
        "--rm",
        "--pull=never",
        "--network=none",
        "--label",
        LABEL + str(BASE / g),
        "-v",
        str(n.BLUEPRINT) + ":/blueprint:ro",
        "-v",
        str(n.CANDIDATE) + ":/candidate:ro",
        "-v",
        str(HERE) + ":/eval:ro",
        "-v",
        str(directory) + ":/report",
        "--entrypoint",
        "/bin/bash",
        read(R / "service-identity.json")["image"],
        "-ec",
        'source /opt/runtime-env.sh; export PYTHONPATH="/blueprint:$PYTHONPATH"; exec /opt/orthrus-runtime/bin/python -B /eval/night_client.py compare /report',
    ]
    with (directory / "stderr.log").open("w") as log:
        sp.run(args, timeout=90, stderr=log)
    return read(directory / "comparison.json")["passed"]


def batches(stage, g):
    key = {2: "windows", 3: "static", 4: "fixed"}[stage]
    cells = [x for x in PLAN[key] if x["group"] == g]
    for profile in ("long", "short"):
        rows = [
            x
            for x in cells
            if (x["profile"]["context"] == 262144) == (profile == "long")
        ]
        if not rows:
            continue
        if stage == 4:
            rows.sort(key=lambda x: not x["restart_before"])
        for arm in rows[0]["arms"]:
            yield profile, arm, rows


def deadline(signum, frame):
    raise TimeoutError("case deadline exceeded")


def unit(stage, g, profile, arm, rows):
    failed = 0
    fixtures = {}
    proc = None
    for x in rows:
        slot = paired(g, x)[x["arms"].index(arm)]
        key = arm + "/" + x["name"]
        if slot.exists():
            if (
                read(slot).get("revision")
                == PLAN["mtp3" if arm == "mtp3" else "orthrus"]
            ):
                continue
        record(stage, g, key, "running")
        signal.signal(signal.SIGALRM, deadline)
        signal.alarm({2: x.get("duration_s", 0) + 6500, 3: 11000, 4: 24200}[stage])
        try:
            if proc is None or proc.poll() is not None:
                if proc is not None:
                    cleanup(g)
                server = Path(
                    tempfile.mkdtemp(prefix=arm + "-" + profile + "-", dir=BASE / g)
                )
                proc, name, url = boot(g, profile, arm, server)
            folder = server / x["name"]
            folder.mkdir(parents=True)
            if stage == 3:
                data = run_static(g, arm, x, server, folder, name, url, fixtures)
            else:
                data = run_profile(g, arm, x, folder, url)
            require(data["tok_s"] > 0, "missing throughput")
            save(
                slot,
                dict(
                    data,
                    group=g,
                    arm=arm,
                    folder=str(folder),
                    revision=PLAN["mtp3" if arm == "mtp3" else "orthrus"],
                ),
            )
            record(stage, g, key, "passed", tok_s=data["tok_s"], path=folder)
        except Exception as exc:
            signal.alarm(0)
            failed += 1
            record(
                stage,
                g,
                key,
                (
                    "timeout"
                    if isinstance(exc, (sp.TimeoutExpired, TimeoutError))
                    else "failed"
                ),
                error=brief(exc),
            )
            try:
                cleanup(g)
            except Exception as e:
                record(stage, g, key + "/cleanup", "failed", error=brief(e))
            proc = None
        finally:
            signal.alarm(0)
    return failed


def timed(stage, g, profile, arm):
    if stage >= 3:
        # An in-flight pre-patch supervisor may start Stage 3 during a catch-up.
        with lock(BASE / ("catchup-" + g + ".lock"), 20700):
            return run_reserved(stage, g, profile, arm)
    return run_reserved(stage, g, profile, arm)


def run_reserved(stage, g, profile, arm):
    rows = next(rows for p, a, rows in batches(stage, g) if (p, a) == (profile, arm))
    if all(
        path.exists()
        and read(path).get("revision") == PLAN["mtp3" if arm == "mtp3" else "orthrus"]
        for x in rows
        for path in [paired(g, x)[x["arms"].index(arm)]]
    ):
        return 0
    with reserve(g):
        try:
            return unit(stage, g, profile, arm, rows)
        finally:
            cleanup(g)


def step(stage, g, task, args, limit):
    record(stage, g, task, "running")
    status = "failed"
    error = ""
    try:
        rc = run_child(PY + args, limit, BASE / g / (task + ".log"))
        status = "passed" if rc == 0 else "partial" if rc == 3 else "failed"
        if rc:
            error = "rc=%d see %s/%s.log" % (rc, g, task)
    except Exception as exc:
        status = (
            "timeout"
            if isinstance(exc, (sp.TimeoutExpired, TimeoutError))
            else "failed"
        )
        error = brief(exc)
    finally:
        try:
            cleanup(g, stage == 1)
            with reserve(g, bind=False):
                pass
        except Exception as exc:
            if status == "passed":
                status = "failed"
            error += " cleanup " + brief(exc)
    record(stage, g, task, status, error=error)
    return status


def lane(stage, g):
    end = time.monotonic() + {2: 27000, 3: 43200, 4: 64800}[stage]
    statuses = []
    for p, a, rows in batches(stage, g):
        try:
            limit = {2: rows[0].get("duration_s", 0) + 6600, 3: 21600, 4: 43200}[stage]
            limit = min(limit, max(1, end - time.monotonic()))
            status = step(
                stage,
                g,
                p + "-" + a + "-s" + str(stage),
                ["unit", str(stage), g, p, a],
                limit,
            )
            statuses.append(status)
        except Exception as exc:
            record(stage, g, p + "-" + a, "failed", error=brief(exc))
            statuses.append("failed")
    if stage == 4:
        for x in PLAN["fixed"]:
            if x["group"] != g:
                continue
            status = "failed"
            error = ""
            try:
                if all(p.exists() for p in paired(g, x)):
                    status = "passed" if compare(g, x) else "regression"
                else:
                    status = "incomplete"
            except Exception as exc:
                error = brief(exc)
                status = "inconclusive"
            finally:
                try:
                    cleanup(g)
                except Exception as exc:
                    error += brief(exc)
                    status = "failed"
            record(stage, g, "compare/" + x["name"], status, error=error)
            statuses.append(status)
    if set(statuses) == {"passed"}:
        return "passed"
    return "failed" if all(s in ("failed", "timeout") for s in statuses) else "partial"


def overview():
    events = []
    if (R / "summary.jsonl").exists():
        for line in (R / "summary.jsonl").read_text().splitlines():
            with contextlib.suppress(ValueError):
                events.append(json.loads(line))
    start = max(
        (i for i, e in enumerate(events) if e["name"] == "wait-phase1"), default=0
    )
    events = events[start:]
    lines = [
        e["name"] for e in events if e["stage"] == 0 and e["name"].startswith("S0 ")
    ][-1:]
    for s in range(1, 6):
        rows = [e for e in events if e["stage"] == s]
        state = next(
            (e["status"] for e in reversed(rows) if e["name"] == "stage"), "waiting"
        )
        if s == 1 and any(e.get("reused") for e in rows):
            state = "passed (复用，未重跑)"
        last = {(e["group"], e["name"]): e for e in rows if e["name"] != "stage"}
        bad = [
            e
            for e in last.values()
            if e["status"] not in ("passed", "skipped", "running")
        ]
        active = [
            g + " " + name for (g, name), e in last.items() if e["status"] == "running"
        ][-3:]
        lines.append(
            f"S{s} {state} 异常记录 {len(bad)} "
            + " ".join(active if state == "running" else [])
        )
    for x in PLAN["windows"]:
        values = [
            read(p)["tok_s"] if p.exists() else None for p in paired(x["group"], x)
        ]
        lines.append(
            str(x["duration_s"])
            + "s tok/s "
            + " ".join(
                a
                + "="
                + (
                    "—"
                    if v is None
                    else f"{v:.2f}"
                    + (f"({100*(v/values[0]-1):+.2f}%)" if i and values[0] else "")
                )
                for i, (a, v) in enumerate(zip(x["arms"], values))
            )
        )
    for label in ("speed", "longswe", "deepspec", "static", "fixed"):
        rows = (
            PLAN["fixed"]
            if label == "fixed"
            else [x for x in PLAN["static"] if label in ("static", x["suite"])]
        )
        ratios = []
        for x in rows:
            m, o = paired(x["group"], x)
            if m.exists() and o.exists():
                a, b = read(m), read(o)
                if a.get("lengths") == b.get("lengths"):
                    ratios.append(100 * (b["tok_s"] / a["tok_s"] - 1))
        lines.append(
            f"{label} 配对 {len(ratios)}/{len(rows)} 胜 {sum(v>0 for v in ratios)}"
            + (f" 平均 {sum(ratios)/len(ratios):+.2f}%" if ratios else "")
        )
    lines.append(
        "本机重冻长度集 "
        + str(
            sum(
                read(p)["origin"] != "frozen" for p in (BASE / "lengths").glob("*.json")
            )
        )
    )
    if events:
        last = events[-1]
        lines.append(
            "最新 "
            + last["name"]
            + " "
            + last["status"]
            + " "
            + str(last.get("error", ""))[:130].replace("\n", " ")
        )
    released = [e for e in events if e["name"] == "release"][-2:]
    if released:
        lines.append(
            "释放 " + " ".join(e["group"] + " " + e["status"] for e in released)
        )
    return "\n".join(lines)


def ais_inputs():
    import importlib.util

    binary = shutil.which("ais_bench")
    if binary is None:
        return None
    spec = importlib.util.find_spec("ais_bench")
    roots = [
        n.WORK / "ais_bench",
        n.WORK.parent / "ais_bench",
        n.WORK / "aisbench",
        Path("/opt/ais_bench"),
    ]
    if spec and spec.origin:
        roots.insert(0, Path(spec.origin).parent)
    roots.extend(Path("/usr/local/lib").glob("python*/site-packages/ais_bench"))
    for base in roots:
        for pkg in (base, base / "ais_bench"):
            cfg = pkg / "benchmark/configs"
            model = cfg / "models/vllm_api/vllm_api_general_chat.py"
            ds = cfg / "datasets/gsm8k/gsm8k_gen_0_shot_cot_chat_prompt.py"
            if not (model.is_file() and ds.is_file()):
                continue
            for data in (
                pkg / "datasets",
                pkg.parent / "datasets",
                n.WORK / "datasets",
                n.WORK / "data",
            ):
                for split in (data / "gsm8k").glob("**/test.jsonl"):
                    if sum(bool(line.strip()) for line in split.open()) == 1319:
                        return binary, pkg, model, ds, data, split
    return None


def run_ais():
    binary, pkg, model, ds, data, split = ais_inputs()
    g = "0123"
    folder = Path(tempfile.mkdtemp(prefix="gsm-", dir=BASE / g))
    overlay = folder / "ais_bench"
    shutil.copytree(
        pkg,
        overlay,
        symlinks=True,
        ignore=lambda path, names: set(names)
        & (
            {"datasets", "__pycache__", ".git", "outputs"}
            if Path(path) == pkg
            else {"__pycache__"}
        ),
    )
    configs = overlay / "benchmark/configs"

    (overlay / "datasets").symlink_to(data, target_is_directory=True)
    (folder / "datasets").symlink_to(data, target_is_directory=True)
    m = overlay / model.relative_to(pkg)
    require(
        not m.is_symlink() and overlay.resolve() in m.resolve().parents,
        "nonlocal model config",
    )
    script = m.read_text()
    require(
        "models" in script and "host_port" in script and "host_ip" in script,
        "unsupported AISBench model config",
    )
    script += (
        f"\nfor entry in models:\n    entry.update(host_ip='127.0.0.1', host_port={PORT[g]}, model='qwen38-tp4', path="
        + repr(str(n.MODEL))
        + ", batch_size=32, max_out_len=2048, retry=0, generation_kwargs=dict(temperature=0,chat_template_kwargs=dict(enable_thinking=False)))\n"
    )
    m.write_text(script)
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        PYTHONPATH=str(folder),
        NO_PROXY="127.0.0.1,localhost",
    )
    require(
        str(overlay)
        in sp.check_output(
            [sys.executable, "-c", "import ais_bench;print(ais_bench.__file__)"],
            env=env,
            cwd=folder,
            text=True,
            timeout=20,
        ),
        "AISBench overlay mismatch",
    )
    save(
        folder / "input.json",
        dict(split=split, sha256=sha256(split), expected=1319, config=ds.name),
    )
    with reserve(g):
        try:
            boot(g, "long", "orthrus", folder)
            sp.run(
                [
                    binary,
                    "--models",
                    model.name,
                    "--datasets",
                    ds.name,
                    "-w",
                    str(folder / "outputs"),
                ],
                env=env,
                cwd=folder,
                timeout=1700,
                check=True,
            )
            reports = list((folder / "outputs").glob("**/summary/*.csv"))
            require(
                reports and any("gsm8k" in f.read_text().lower() for f in reports),
                "no GSM8K score",
            )
            print("AISBench outputs", reports)
        finally:
            cleanup(g)


def ais():
    if not ais_inputs():
        record(
            5,
            "0123",
            "gsm8k",
            "skipped",
            error="No local 1319-test split with compatible offline AISBench recipe",
        )
        return "skipped"
    return step(5, "0123", "gsm8k", ["ais"], 1800)


def stage_run(stage):
    record(stage, "all", "stage", "running")
    status = "failed"
    error = ""
    try:
        if stage == 1:
            report = PH / "separate/4567/runtime.json"
            if report.exists() and read(report)["status"] == "passed":
                status = "passed"
            else:
                status = step(1, "4567", "separate", ["separate"], 1200)
                if (
                    status == "failed"
                    and report.exists()
                    and read(report)["status"] == "partial"
                ):
                    status = "partial"
        elif stage == 5:
            status = ais()
        else:
            if stage == 3:
                try:
                    refs()
                except Exception as exc:
                    record(3, "all", "length-import", "skipped", error=brief(exc))
            with futures.ThreadPoolExecutor(2) as pool:
                workers = [pool.submit(lane, stage, g) for g in GROUPS]
                states = [w.result() for w in workers]
            status = states[0] if states[0] == states[1] else "partial"
    except Exception as exc:
        error = brief(exc)
    finally:
        record(stage, "all", "stage", status, error=error)


def events():
    with (R / "summary.jsonl").open() as log:
        for line in log:
            with contextlib.suppress(ValueError):
                yield json.loads(line)


def diagnose():
    for g in GROUPS:
        failures = [
            e
            for e in events()
            if e["stage"] == 2
            and e["group"] == g
            and e["name"].startswith("mtp3/")
            and e.get("error")
        ]
        if failures:
            print(g, "MTP3 首错", failures[0]["error"].replace("\n", " ")[:260])
        dirs = sorted((BASE / g).glob("mtp3-long-*"), key=lambda p: p.stat().st_mtime)
        if not dirs:
            continue
        for log in [
            dirs[0] / "server.log",
            *dirs[0].glob("agentx-*/console.log"),
            *dirs[0].glob("agentx-*/out/c32/client.log"),
        ]:
            if log.exists():
                with log.open(errors="replace") as f:
                    first = next(
                        (
                            line
                            for line in f
                            if re.search(
                                r"(?i)address already in use|error while attempting to bind|[a-z]+Error:|^fatal:|^docker:|^ERROR:.*[Ee]rrno",
                                line,
                            )
                        ),
                        None,
                    )
                if first:
                    print(g, log.name, first.strip()[:240])


def fast_retry(g):
    with lock(BASE / ("catchup-" + g + ".lock")):
        rows = list(events())
        if any(e["stage"] >= 3 for e in rows):
            return
        last = [e for e in rows if e["group"] == g and e["name"] == "long-orthrus-s2"]
        if not last or last[-1]["status"] not in {"failed", "partial", "timeout"}:
            return
        # The old controller logs its final 4567 task only after releasing its resources.
        with reserve(g, bind=False):
            pass
        record(2, g, "catchup", "running")
        result = lane(2, g)
        record(2, g, "catchup", result)


def repair():
    require(socket.gethostname().split(".")[0] == "node7", "node7 only")
    require(
        (R / "night-path.txt").read_text().strip() == str(HERE), "not current campaign"
    )
    with lock(BASE / "port-repair.lock"):
        require(
            any(
                e["stage"] == 1 and e["name"] == "stage" and e["status"] == "passed"
                for e in events()
            ),
            "Stage 1 has not passed",
        )
        try:
            fast_retry("4567")
        except Exception as exc:
            record(2, "4567", "catchup", "failed", error=brief(exc))
        # Never terminate the supervisor or its current clients. Wait for both locks
        # before reconciling any missing points. Do not re-run calibration or AIS.
        with lock(R / ".night.lock", 180000), lock(R / ".campaign.lock", 120):
            require(
                run_child(PY + ["verify"], 900, BASE / "verify.log") == 0,
                "identity mismatch",
            )
            try:
                for stage in (2, 3, 4):
                    key = {2: "windows", 3: "static", 4: "fixed"}[stage]
                    complete = all(
                        p.exists() for x in PLAN[key] for p in paired(x["group"], x)
                    )
                    if not complete:
                        stage_run(stage)
                    elif stage == 4:
                        # Preserve all official comparator decisions, including regressions.
                        latest = {
                            e["name"]: e["status"]
                            for e in events()
                            if e["stage"] == 4 and e["name"].startswith("compare/")
                        }
                        if len(latest) == 15 and set(latest.values()) == {"passed"}:
                            record(stage, "all", "stage", "passed")
                    else:
                        record(stage, "all", "stage", "passed")
            finally:
                for g in GROUPS:
                    try:
                        with reserve(g, bind=False):
                            pass
                        record(0, g, "release", "passed")
                    except Exception as exc:
                        record(0, g, "release", "failed", error=brief(exc))
                (R / "final-summary.txt").write_text(overview() + "\n")


def main():
    require(socket.gethostname().split(".")[0] == "node7", "node7 only")
    BASE.mkdir(exist_ok=True)
    for g in GROUPS:
        (BASE / g).mkdir(exist_ok=True)
    with lock(R / ".night.lock"):
        (R / "night.pid").write_text(str(os.getpid()))
        (R / "night-path.txt").write_text(str(HERE) + "\n")
        check_ports()
        separate_report = PH / "separate/4567/runtime.json"
        reuse = (
            separate_report.is_file()
            and read(separate_report)["status"] == "passed"
            and (BASE / "matrix.json").exists()
            and (R / "summary.jsonl").is_file()
            and any(
                e["stage"] == 0
                and e["name"] == "384/384 preserved, Step500 verified"
                and e["status"] == "passed"
                for e in events()
            )
        )
        record(0, "all", "wait-phase1", "running")
        with contextlib.ExitStack() as stack:
            try:
                stack.enter_context(lock(R / ".campaign.lock", 1200))
            except BlockingIOError:
                # Stop only prior containers under this exact Phase 1 directory.
                for g in GROUPS:
                    cleanup(g, not reuse)
                stack.enter_context(lock(R / ".campaign.lock", 120))
            try:
                for g in GROUPS:
                    cleanup(g, not reuse)
                require(
                    run_child(PY + ["verify"], 900, BASE / "verify.log") == 0,
                    "preflight failed, see night/verify.log",
                )
                record(0, "all", "384/384 preserved, Step500 verified", "passed")
                if reuse:
                    record(0, "all", "S0 384/384 已复用，仅复核 SHA 和凭证", "passed")
                    record(1, "all", "stage", "passed", reused=True)
                for s in range(2 if reuse else 1, 6):
                    try:
                        stage_run(s)
                    except Exception as exc:
                        record(s, "all", "stage", "failed", error=brief(exc))
            except Exception as exc:
                record(0, "all", "preflight", "failed", error=brief(exc))
            finally:
                for g in GROUPS:
                    try:
                        cleanup(g)
                        with reserve(g, bind=False):
                            pass
                        record(0, g, "release", "passed")
                    except Exception as exc:
                        record(0, g, "release", "failed", error=brief(exc))
                (R / "final-summary.txt").write_text(overview() + "\n")


if __name__ == "__main__":
    action, *argv = sys.argv[1:]
    if action == "repair":
        repair()
    elif action == "diagnose":
        diagnose()
    elif action == "verify":
        preflight()
    elif action == "ais":
        run_ais()
    elif action == "separate":
        separate()
    elif action == "unit":
        sys.exit(3 if timed(int(argv[0]), *argv[1:]) else 0)
    elif action == "overview":
        print(overview())
    elif action == "run":
        main()
    else:
        raise ValueError(action)
