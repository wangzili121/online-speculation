"""Node7 supervisor. Only exact campaign labels are eligible for cleanup."""

import concurrent.futures as futures
import contextlib
import argparse
import fcntl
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
import uuid
from pathlib import Path
from eval_runtime import PORT, check_ports, get, ready, wait_bind, warmup

import newtpf_node7 as n
from newtpf_phase0 import require, read
from newtpf_plan import plan, sha256

R, HERE = n.ROOT, n.HERE
BASE = R / "night"
SUPPLEMENT = False
STEP = None


def configure(tag, step, results_dir=None, *, supplement=False):
    global R, PH, BASE, SUPPLEMENT, STEP
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}", tag), "Invalid run tag")
    require(type(step) is int and step >= 0, "Invalid training step")
    SUPPLEMENT, STEP = supplement, step
    if SUPPLEMENT:
        R = n.initial.RUN
        require(results_dir is None or results_dir.resolve() == R.resolve(),
                "Supplement requires the original campaign")
        BASE = R / ("night-v2" if tag == "v2-clean" else "night-" + tag)
    else:
        R = results_dir or n.initial.RESULTS / ("eval-step%d-" % STEP + tag)
        require(R.is_absolute() and R.parent.resolve() == n.initial.RESULTS.resolve()
                and R.name not in ("", ".", "..") and not R.is_symlink()
                and R.resolve() != n.initial.RUN.resolve(), "Expected a new results directory")
        R = R.resolve()
        BASE = R / "night"
    n.ROOT = R
    n.CANDIDATE = R / "orth-serving"
    PH = R / "phase1"
    if os.getenv("NIGHT_CLEAN_REV"):
        select_relay()


def select_relay():
    """Parent and isolated unit subprocesses must see exactly the same pairs."""
    import clean_v2

    revision = clean_v2.revision(os.environ["NIGHT_CLEAN_REV"])
    require(not SUPPLEMENT and read(R / "manifest.json")["orthrus"] == revision,
            "Invalid clean-v2 campaign")
    PLAN["orthrus"] = revision
    for key in clean_v2.SCHEDULE_OVERRIDES:
        PLAN["orth_flags"].pop(key, None)
    for window in PLAN["windows"]:
        window["arms"] = ["mtp3", "orthrus"]
    selected = read(R / "retest.json")
    for key in ("static", "fixed"):
        wanted = set(selected[key])
        PLAN[key] = [x for x in PLAN[key] if x["name"] in wanted]
        require(len(PLAN[key]) == len(wanted), "Unknown retest point")
    for point in PLAN["static"]:
        group = selected.get("retest_groups", {}).get(point["name"])
        if group:
            point.update(group=group, cards=PLAN["groups"][group])


def control():
    return BASE if SUPPLEMENT else R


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


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(".tmp-" + path.name + str(time.time_ns()))
    temp.write_text(json.dumps(obj, ensure_ascii=False, default=str))
    temp.replace(path)


def record(stage, group, name, status, **fields):
    row = dict(stage=stage, group=group, name=name, status=status, ts=time.time(), **fields)
    with (control() / "summary.jsonl").open("a") as f:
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
            wait_bind(port)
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


def greedy_passed():
    for g, total in zip(GROUPS, (256, 128)):
        path = PH / g / "greedy.json"
        if not path.is_file():
            return False
        a = read(path)
        if a["tokens"] != total or a["mismatches"] or a["text_errors"]:
            return False
    return True


def preflight():
    manifest = read(R / "manifest.json")
    require(
        manifest["host"] == "node7"
        and all(manifest[k] == PLAN[k] for k in ("orthrus", "mtp3", "blueprint")),
        "revision mismatch",
    )
    raw = manifest["head"]
    for x in raw["shards"]:
        require(sha256(n.initial.HEAD / x["name"]) == x["sha256"], "bad weight")
    info = read(R / "service-identity.json")
    require(
        info["image"] == manifest["head"]["image_id"]
        and cmd("docker", "image", "inspect", "--format", "{{.Id}}", info["image"])
        == info["image"],
        "image mismatch",
    )
    head = Path(info["head"])
    meta = n.verify_head(head, raw, STEP)
    require(info["source"] == PLAN["orthrus"] and
            info.get("training_step", STEP) == STEP and
            info.get("input_rank_sha256", meta["input_rank_sha256"]) == meta["input_rank_sha256"] and
            read(R / "head-conversion.json") == meta, "Converted head receipt mismatch")
    for file, digest in info["files"].items():
        require(sha256(n.CANDIDATE / file) == digest, "identity changed " + file)
    save(control() / "head-identity.json", dict(
        training_step=meta["training_step"], head_dir=str(n.initial.HEAD),
        manifest_head_dir=raw["path"],
        input_tp=meta["input_tp"], input_rank_sha256=meta["input_rank_sha256"],
        tp2_cache_dir=str(head), rank_sha256=meta["rank_sha256"],
    ))
    require(greedy_passed(), "Missing or invalid greedy evidence")
    n.verify_blueprint(n.BLUEPRINT, read(HERE / "newtpf_blueprint.json"))
    save(BASE / "matrix.json", PLAN)


def separate():
    n.verify_blueprint(n.BLUEPRINT, read(HERE / "newtpf_blueprint.json"))
    prior = PH / "4567/runtime.json"
    if prior.exists() and read(prior)["status"] == "passed":
        return
    require(not SUPPLEMENT, "Read-only Phase 1")
    # The container verifies the saved evidence hashes directly, even after a timeout.
    info = read(R / "service-identity.json")
    dest = PH / "separate"
    if dest.exists():
        dest.rename(PH / ("separate-prior-" + str(time.time_ns())))
    dest.mkdir()
    require(
        n.group("4567", Path(info["head"]), info["image"], None, dest, behavior=True) == 0,
        "separate runtime failed",
    )
    require(read(dest / "4567/runtime.json")["status"] == "passed", "partial")


def template(g):
    a = read(PH / g / "launch.json")
    require(
        a["cards"] == PLAN["groups"][g] and "--init" in a["argv"],
        "invalid phase1 docker template",
    )
    head = read(R / "service-identity.json")["head"]
    require(head + ":/head:ro" in a["argv"], "Phase 1 template points to another head")
    return a


def env_for(profile, arm):
    env = dict(COMMON)
    if arm == "ar":
        require(os.getenv("NIGHT_C64") == "1", "AR only for C64")
        env.update(C64_AR="1", SOURCE_REV=PLAN["mtp3"])
    elif arm == "mtp3":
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
        if os.getenv("NIGHT_CLEAN_REV") or os.getenv("CLEAN_V2") == "1":
            import clean_v2

            clean_v2.use_defaults(env)
        if profile == "short":
            env.update(TP4_ORTHRUS_COMPACT_HEAP=0, TP4_ORTHRUS_SHARDED_EMBEDDING=0)
    return env


def options(g, profile, arm, folder, image, argv):
    a = argv[: argv.index("--entrypoint")]
    out = a[: a.index("--name")] + [
        "--name",
        f"nt{STEP}-{g}-{folder.name}",
        "--label",
        LABEL + str(BASE / g),
    ]
    env = {}
    for i in range(a.index("--label") + 2, len(a), 2):
        flag, val = a[i : i + 2]
        if flag == "-e":
            k, v = val.split("=", 1)
            if not k.startswith(("TP4_", "ORTHRUS_")) and k != "CLEAN_V2":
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
    if os.getenv("NIGHT_C64") == "1":
        env["NIGHT_C64"] = "1"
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


def boot(g, profile, arm, folder):
    import newtpf_articles
    import native_mtp

    src = n.CANDIDATE
    if arm in ("mtp3", "ar"):
        with lock(BASE / "mtp3-source.lock", 300):
            src = newtpf_articles.mtp3_source()
    cache = BASE / g / ("jit-" + profile + "-" + ("ar" if arm == "ar" else "mtp3" if arm == "mtp3" else "orth"))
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
    m = ready(proc, url, 2400, get)
    save(folder / "ready.json", m)
    if arm == "ar":
        require(m["config"]["mtp_draft_count"] == 0, "AR configuration")
    elif arm == "mtp3":
        native_mtp.counters(m)
    elif os.getenv("NIGHT_CLEAN_REV"):
        import clean_v2

        clean_v2.check_metrics(m, read(folder / "config.json"))
    else:
        s = m["tp4"]["speculative"]
        require(
            s["dynamic_width"]["widths"] == [4, 8, 16] and s["entropy_wave_packing"],
            "dynamic width",
        )
        if profile == "long":
            require(
                s["effective_prefix_entries"] == 64 and not s["host_prefix_mirror_active"],
                "prefix state",
            )
            require(
                m["scheduler"]["max_admission_overtakes"] == (0 if arm.endswith("fifo") else 2),
                "scheduler",
            )
            require(abs(float(m["scheduler"]["decode_quota_min"]) - 0.4) < 1e-6, "quota")
    return proc, args[args.index("--name") + 1], url


def refs(missing):
    # Transfer only the immutable length vectors, never benchmark numbers.
    remote = """import glob,json,sys
missing=set(json.loads(sys.argv[1]))
for p in glob.glob('/workspace/models/wangzili/orthrus-eval-work/results/tp4-static-8688d83.dvuOmA/*/*/*/*/mtp3-natural/*/reference.json'):
 d=json.load(open(p)); h=d['provenance']
 if h['dataset'] in missing and h['arm']=='mtp3' and h['launch'].startswith('27b5d34') and h['output_policy']=='natural':
  print(json.dumps([h['dataset'],h['fixture_sha256'],[[r['id'],r['prompt_tokens'],r['completion_tokens']] for r in d['requests']]]))"""
    result = sp.run(
        [
            "ssh",
            "-oBatchMode=yes",
            "-oConnectTimeout=6",
            "-oStrictHostKeyChecking=yes",
            "root@7.150.0.37",
            "python3 -B - '" + json.dumps(sorted(missing)) + "'",
        ],
        input=remote,
        text=True,
        capture_output=True,
        timeout=40,
        check=True,
    )
    vectors = {}
    for line in result.stdout.splitlines():
        dataset, digest, rows = json.loads(line)
        require(dataset in missing, "Unexpected dataset")
        item = dict(digest=digest, rows=rows, origin="frozen")
        require(dataset not in vectors or vectors[dataset] == item, "Conflicting lengths " + dataset)
        vectors[dataset] = item
    return vectors


def valid_lengths(item, data, digest, ds):
    if not isinstance(item, dict) or not isinstance(item.get("rows"), list):
        return False
    if not all(isinstance(r, list) and len(r) == 3 for r in item["rows"]):
        return False
    return (item.get("origin") == "frozen" and item.get("digest") == digest
            and [[r["id"], len(r["tokens"])] for r in data["rows"][ds]]
            == [r[:2] for r in item["rows"]]
            and all(type(r[2]) is int and 0 < r[2] <= data["max_tokens"]
                    for r in item["rows"]))


def reuse_lengths():
    """Prefer local vectors and request only missing datasets from the node8 archive."""
    source = (R if SUPPLEMENT else n.initial.RUN) / "night" / "lengths"
    selected = None
    if os.getenv("NIGHT_CLEAN_REV"):
        source = Path(read(R / "retest.json")["prior"]) / "night" / "lengths"
        selected = {x["dataset"] for x in PLAN["static"]}
    evidence, missing = {}, {}
    for suite, datasets in n.plan.SUITES.items():
        if selected is not None:
            datasets = [ds for ds in datasets if ds in selected]
            if not datasets:
                continue
        path = fixture(suite)
        data, digest = read(path), sha256(path)
        for ds in datasets:
            local = source / (ds + ".json")
            if local.is_file():
                try:
                    item = read(local)
                except ValueError:
                    item = None
                if valid_lengths(item, data, digest, ds):
                    save(BASE / "lengths" / local.name, item)
                    evidence[str(local)] = sha256(local)
                    continue
            missing[ds] = data, digest
    if missing:
        remote = refs(missing)
        for ds, (data, digest) in missing.items():
            require(ds in remote and valid_lengths(remote[ds], data, digest, ds),
                    "Missing or invalid frozen lengths " + ds)
            dest = BASE / "lengths" / (ds + ".json")
            save(dest, remote[ds])
            evidence["node8/" + ds] = sha256(dest)
    save(BASE / "length-sources.json", evidence)
    return evidence


def fixture(suite):
    if suite != "speed":
        return n.fixture(suite, BASE)
    path = n.WORK / "ultimate-fixtures/speed.json"
    if not path.exists():
        path = (
            n.initial.BACKUP
            / Path((n.initial.BACKUP / "latest-pr28-new-head.txt").read_text().strip()).name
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
        namespace = f"static-{ds}-c{c}-{arm}-{uuid.uuid4().hex[:12]}"
        require(len(namespace) <= 64, "Namespace too long")
        dest.mkdir(exist_ok=True)
        save(
            dest / "case.json",
            dict(
                namespace=namespace,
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

    vector = read(ref)
    require(valid_lengths(vector, data, digest, ds), "Invalid frozen lengths " + ds)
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
    if os.getenv("NIGHT_C64") == "1":
        env.update(NIGHT_C64="1", AIPERF_DATASET_MMAP_CACHE_DIR=folder / "mmap")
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
            "64" if os.getenv("NIGHT_C64") == "1" else "32",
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
    c = "c64" if os.getenv("NIGHT_C64") == "1" else "c32"
    p = folder / "out" / (c if duration else x["name"])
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
                timeout=(duration + (7800 if c == "c64" else 3900) if duration else 21600),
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
    if os.getenv("NIGHT_CLEAN_REV") and role == "orthrus":
        import clean_v2

        config = read(folder.parent / "config.json")
        for boundary in ("before", "after"):
            clean_v2.check_metrics(read(p / ("metrics-" + boundary + ".txt")), config)
    if not duration:
        before, after = [
            read(p / ("metrics-" + k + ".txt"))["tp4"]["cache"] for k in ("before", "after")
        ]
        initial_hits = before["prefix_cache_hits_tokens"]
        hits = after["prefix_cache_hits_tokens"] - initial_hits
        require(not x["restart_before"] or initial_hits == 0, "Cold cache hits before measurement")
        require(hits >= 0, "Prefix cache counter decreased")
        result.update(prefix_cache_hits_tokens_before=initial_hits, prefix_cache_hits_tokens=hits)
    if duration:
        require("--unsafe-override" not in read(p / "command.json"), "unsafe AgentX")
        import native_mtp

        b, e = [read(p / ("metrics-" + k + ".txt")) for k in ("before", "after")]

        def counters(m):
            return native_mtp.counters(m) if role == "mtp3" else m["tp4"]["speculative"]

        a, z = counters(b), counters(e)
        rounds = z["rounds"] - a["rounds"]
        result.update(accepted=(z["accepted"] - a["accepted"]) / rounds, valid=True)
        if c == "c64":
            from c64_monitor import validate, summarize
            validate(b, e)
            result.update(summarize(p / "runtime-samples.jsonl"))
            require(result["peak"] and result["peak"] > 0, "missing peak HBM")
            require(not d.get("error_summary"), "AgentX error summary")
            result.update(http_429=0, http_5xx=0, timeouts=0, completed=v["completed"])
        if os.getenv("NIGHT_CLEAN_REV") and role == "orthrus":
            result.update(closed_loop_calls=z["closed_loop_calls"] - a["closed_loop_calls"],
                          closed_loop_hits=z["closed_loop_hits"] - a["closed_loop_hits"])
            require(result["closed_loop_calls"] > 0, "No AgentX closed-loop calls")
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


def compare(g, x, *, repair=None):
    directory = BASE / g / "comparison" / x["name"]
    label = LABEL + str(BASE / g)
    package = n.CANDIDATE
    if repair is not None:
        directory = repair / "comparison" / g / x["name"]
        package = repair / "candidate"
        label = "qwen38.deepspec.recheck=" + str(directory)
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
        label,
        "-v",
        str(n.BLUEPRINT) + ":/blueprint:ro",
        "-v",
        str(package) + ":/candidate:ro",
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
    output = directory / "comparison.json"
    output.unlink(missing_ok=True)
    with (directory / "stderr.log").open("w") as log:
        result = sp.run(args, timeout=90, stdout=sp.PIPE, stderr=log)
    if not output.is_file():
        reason = (directory / "stderr.log").read_text(errors="replace").strip()
        raise RuntimeError(f"Comparator rc={result.returncode}: {reason[-240:] or 'no report'}")
    report = read(output)
    require("error" not in report, report.get("error"))
    require(result.returncode == (0 if report["passed"] else 2), "Comparator exit mismatch")
    return report["passed"]


def phase_points(key):
    """The supervisor and unit subprocesses share the same immutable full matrix."""
    phase = os.getenv("NIGHT_PHASE") if os.getenv("NIGHT_CLEAN_REV") else None
    if key == "windows" or phase not in ("quick", "remaining"):
        return PLAN[key]
    quick = set(read(R / "retest.json")["quick"][key])
    return [x for x in PLAN[key] if (x["name"] in quick) == (phase == "quick")]


def batches(stage, g):
    key = {2: "windows", 3: "static", 4: "fixed"}[stage]
    cells = [x for x in phase_points(key) if x["group"] == g]
    for profile in ("long", "short"):
        rows = [x for x in cells if (x["profile"]["context"] == 262144) == (profile == "long")]
        if not rows:
            continue
        for arm in rows[0]["arms"]:
            yield profile, arm, rows


def deadline(signum, frame):
    raise TimeoutError("case deadline exceeded")


def unit(stage, g, profile, arm, rows):
    failed = 0
    fixtures = {}
    proc = None
    warmed = set()
    for x in rows:
        slot = paired(g, x)[x["arms"].index(arm)]
        key = arm + "/" + x["name"]
        if slot.exists():
            if read(slot).get("revision") == PLAN["mtp3" if arm == "mtp3" else "orthrus"]:
                continue
        record(stage, g, key, "running")
        signal.signal(signal.SIGALRM, deadline)
        signal.alarm({2: x.get("duration_s", 0) + 6500, 3: 11000, 4: 24200}[stage])
        try:
            if proc is None or proc.poll() is not None or x.get("restart_before"):
                if proc is not None:
                    cleanup(g)
                    proc.wait(timeout=30)
                warmed.clear()
                server = Path(tempfile.mkdtemp(prefix=arm + "-" + profile + "-", dir=BASE / g))
                proc, name, url = boot(g, profile, arm, server)
            if stage in (3, 4):
                c = x["concurrency"] if stage == 3 else x["case"]["concurrency"]
                namespace = f"warmup-{server.name}-c{c}"
                if c not in warmed:
                    warmup(url, c, namespace)
                    warmed.add(c)
                pid = get(url + "/metrics")["pid"]
                container_pid = int(cmd("docker", "inspect", "--format", "{{.State.Pid}}", name))
                require(pid > 0 and container_pid > 0, "Service PID missing")
            folder = server / x["name"]
            folder.mkdir(parents=True)
            if stage == 3:
                data = run_static(g, arm, x, server, folder, name, url, fixtures)
            else:
                data = run_profile(g, arm, x, folder, url)
            if stage in (3, 4):
                data.update(
                    server_pid=pid,
                    container_pid=container_pid,
                    container_name=name,
                    warmup_namespace=namespace,
                )
            require(data["tok_s"] > 0, "missing throughput")
            save(
                slot,
                dict(
                    data,
                    group=g,
                    arm=arm,
                    folder=str(folder),
                    revision=PLAN["mtp3" if arm == "mtp3" else "orthrus"],
                    training_step=STEP,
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
                ("timeout" if isinstance(exc, (sp.TimeoutExpired, TimeoutError)) else "failed"),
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
    rows = next(rows for p, a, rows in batches(stage, g) if (p, a) == (profile, arm))
    if all(
        path.exists() and read(path).get("revision") == PLAN["mtp3" if arm == "mtp3" else "orthrus"]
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
        for x in phase_points("fixed"):
            if x["group"] != g:
                continue
            status = "failed"
            error = ""
            try:
                if all(p.exists() for p in paired(g, x)):
                    status = "passed" if compare(g, x) else "regression"
                    if x["case"]["osl"] == 1:
                        status = "ttft_only_" + status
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
    if set(statuses) <= {"passed", "ttft_only_passed"}:
        return "passed"
    return "failed" if all(s in ("failed", "timeout") for s in statuses) else "partial"


def overview():
    events = []
    if (control() / "summary.jsonl").exists():
        for line in (control() / "summary.jsonl").read_text().splitlines():
            with contextlib.suppress(ValueError):
                events.append(json.loads(line))
    start = max((i for i, e in enumerate(events) if e["name"] == "wait-phase1"), default=0)
    events = events[start:]
    lines = [e["name"] for e in events if e["stage"] == 0 and e["name"].startswith("S0 ")][-1:]
    for s in range(1, 6):
        rows = [e for e in events if e["stage"] == s]
        state = next((e["status"] for e in reversed(rows) if e["name"] == "stage"), "waiting")
        if s == 1 and any(e.get("reused") for e in rows):
            state = "passed (复用，未重跑)"
        last = {(e["group"], e["name"]): e for e in rows if e["name"] != "stage"}
        bad = [
            e
            for e in last.values()
            if e["status"] not in ("passed", "skipped", "running", "ttft_only_passed")
        ]
        active = [g + " " + name for (g, name), e in last.items() if e["status"] == "running"][-3:]
        lines.append(
            f"S{s} {state} 异常记录 {len(bad)} " + " ".join(active if state == "running" else [])
        )
    for x in PLAN["windows"]:
        paths = paired(x["group"], x)
        if SUPPLEMENT:
            paths = [R / "night" / p.relative_to(BASE) for p in paths]
        points = [read(p) if p.exists() else None for p in paths]
        values = [point["tok_s"] if point else None for point in points]
        lines.append(
            str(x["duration_s"])
            + "s tok/s "
            + " ".join(
                a
                + "="
                + (
                    "—"
                    if v is None
                    else f"{v:.2f}" + (f"({100*(v/values[0]-1):+.2f}%)" if i and values[0] else "")
                )
                for i, (a, v) in enumerate(zip(x["arms"], values))
            )
        )
        if os.getenv("NIGHT_CLEAN_REV") and all(points):
            parts = []
            for arm, point in zip(x["arms"], points):
                ttft = point.get("ttft") or {}
                values = [ttft.get(key) for key in ("avg", "p50", "p95")]
                parts.append(arm + "=" + "/".join(
                    f"{v:.1f}" if isinstance(v, (int, float)) else "—" for v in values))
            lines.append(f'{x["duration_s"]}s TTFT avg/p50/p95 ms ' + " ".join(parts))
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
        + str(sum(read(p)["origin"] != "frozen" for p in (BASE / "lengths").glob("*.json")))
    )
    if events:
        last = events[-1]
        lines.append(
            "最新 "
            + last["name"]
            + " "
            + last["status"]
            + " "
            + ("see log" if last.get("error") else "")
        )
    released = [e for e in events if e["name"] == "release"][-2:]
    if released:
        lines.append("释放 " + " ".join(e["group"] + " " + e["status"] for e in released))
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
                status = step(1, "4567", "separate", ["separate"], 1800)
                if status == "failed" and report.exists() and read(report)["status"] == "partial":
                    status = "partial"
        elif stage == 5:
            status = ais()
        else:
            if stage == 3 and not SUPPLEMENT and not (
                os.getenv("NIGHT_CLEAN_REV") and os.getenv("NIGHT_PHASE") in ("quick", "remaining")
            ):
                reuse_lengths()
            with futures.ThreadPoolExecutor(2) as pool:
                workers = [pool.submit(lane, stage, g) for g in GROUPS]
                states = [w.result() for w in workers]
            status = states[0] if states[0] == states[1] else "partial"
    except Exception as exc:
        error = brief(exc)
    finally:
        record(stage, "all", "stage", status, error=error)
    return status


def events():
    with (control() / "summary.jsonl").open() as log:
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


def reuse_evidence():
    """Verify all prerequisites before any server starts. Only copy length vectors."""
    original = R / "night"
    require(read(original / "matrix.json") == json.loads(json.dumps(PLAN)), "Matrix mismatch")
    for path in (PH / "4567/static.json", PH / "separate/4567/runtime.json"):
        report = read(path)
        require(
            report["status"] == "passed"
            and report["checks"]
            and all(check["status"] == "passed" for check in report["checks"]),
            "Blueprint " + str(path),
        )
    evidence = {}
    for window in PLAN["windows"]:
        for arm, slot in zip(window["arms"], paired(window["group"], window)):
            path = original / slot.relative_to(BASE)
            point = read(path)
            require(
                point["revision"] == PLAN["mtp3" if arm == "mtp3" else "orthrus"]
                and point["group"] == window["group"]
                and point["arm"] == arm
                and point["valid"] is True
                and point["tok_s"] > 0,
                "AgentX " + str(path),
            )
            cell = Path(point["directory"]).resolve()
            require((original / window["group"]).resolve() in cell.parents, "AgentX directory")
            receipt = read(cell / "validation.json")
            require(
                receipt["valid"] is True
                and receipt["submission_valid"] is True
                and receipt["completed"] > 0
                and receipt["returncode"] == 0,
                "AgentX validation",
            )
            command = read(cell / "command.json")
            require("--unsafe-override" not in command, "Unsafe AgentX")
            for key, value in (
                ("--scenario", window["scenario"]),
                ("--public-dataset", window["dataset"]),
                ("--random-seed", window["seed"]),
                ("--concurrency", window["concurrency"]),
                ("--cache-bust", window["cache_bust"]),
                ("--benchmark-duration", window["duration_s"]),
            ):
                require(command[command.index(key) + 1] == str(value), "AgentX " + key)
            require(
                json.loads(command[command.index("--extra-inputs") + 1])["ignore_eos"] is True,
                "AgentX ignore_eos",
            )
            evidence[str(path)] = sha256(path)
            evidence[str(cell / "validation.json")] = sha256(cell / "validation.json")
            evidence[str(cell / "command.json")] = sha256(cell / "command.json")
    evidence.update(reuse_lengths())
    for path in (
        R / "manifest.json",
        R / "service-identity.json",
        PH / "0123/greedy.json",
        PH / "4567/greedy.json",
        PH / "4567/static.json",
        PH / "separate/4567/runtime.json",
    ):
        evidence[str(path)] = sha256(path)
    save(BASE / "reused.json", evidence)


def verify_checkpoint(root, head):
    path = root / "manifest.json"
    require(path.is_file(), "Existing campaign has no manifest.json: " + str(root))
    manifest = read(path)
    prior = manifest["head"]
    shards = prior["shards"]
    hashes = {s["name"]: s["sha256"] for s in shards}
    require(len(shards) == len(hashes) == 4 and
            head["input_rank_sha256"] == prior.get("input_rank_sha256", hashes) == hashes and
            prior.get("training_step", head["training_step"]) == head["training_step"] and
            all(s["step"] == head["training_step"] for s in shards),
            "Selected checkpoint does not match the original campaign (TP4 SHA256 or step): " + str(root))
    require(manifest["host"] == "node7" and
            all(manifest[k] == PLAN[k] for k in ("orthrus", "mtp3", "blueprint")),
            "Existing campaign revision mismatch")


def fresh_phase1(head):
    if not (R / "manifest.json").exists():
        save(
            R / "manifest.json",
            dict(
                host="node7",
                head=head,
                orthrus=PLAN["orthrus"],
                mtp3=PLAN["mtp3"],
                blueprint=PLAN["blueprint"],
            ),
        )
    converted, image = n.stage(expected_step=STEP)
    if PH.exists():
        PH.rename(R / ("phase1-incomplete-" + str(time.time_ns())))
    n.run_phase1(converted, image)


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", choices=("3,4", "0,1,2,3,4"), default="0,1,2,3,4")
    parser.add_argument("--run-tag")
    parser.add_argument("--step", type=int, help="Optional assertion against the TP4 checkpoint step")
    parser.add_argument("--head-dir", type=Path, help="TP4 deployment shards (default: %(default)s)", default=n.initial.HEAD)
    parser.add_argument("--results-dir", type=Path, help="New campaign directory, or original campaign for 3,4")
    args = parser.parse_args(argv)
    full = args.stages == "0,1,2,3,4"
    tag = args.run_tag or ("clean" if full else "v2-clean")
    require(socket.gethostname().split(".")[0] == "node7", "node7 only")
    check_ports()
    with lock(n.initial.RUN / ".night.lock"), lock(n.initial.RUN / ".campaign.lock"):
        n.initial.HEAD = args.head_dir.resolve(strict=True)
        head = n.initial.head_identity(expected_step=args.step, head_dir=n.initial.HEAD)
        configure(tag, head["training_step"], args.results_dir, supplement=not full)
        resume = full and R.exists()
        if resume or SUPPLEMENT:
            verify_checkpoint(R, head)
        os.environ.update(
            NIGHT_RUN_TAG=tag, NIGHT_STEP=str(STEP), NIGHT_HEAD_DIR=str(n.initial.HEAD),
            NIGHT_RESULTS_DIR=str(R), NIGHT_SUPPLEMENT=str(int(SUPPLEMENT)), **COMMON,
        )
        n.initial.idle()
        if full and not resume:
            R.mkdir()
        BASE.mkdir(exist_ok=resume)
        for g in GROUPS:
            (BASE / g).mkdir(exist_ok=resume)
        (control() / "night.pid").write_text(str(os.getpid()))
        (control() / "night-path.txt").write_text(str(HERE) + "\n")
        record(0, "all", "wait-phase1", "running")
        try:
            reuse_greedy = SUPPLEMENT or (resume and greedy_passed())
            if not reuse_greedy:
                fresh_phase1(head)
            preflight()
            if SUPPLEMENT:
                reuse_evidence()
            record(0, "all", "S0 384/384", "passed", reused=reuse_greedy, training_step=STEP)
            if SUPPLEMENT:
                runtime_status = agentx = "passed"
                for stage in (1, 2):
                    record(stage, "all", "stage", "passed", reused=True)
            else:
                runtime_status = stage_run(1)
                agentx = stage_run(2)
            static = stage_run(3)
            fixed = stage_run(4)
            complete = agentx == static == fixed == "passed"
        except Exception as exc:
            record(0, "all", "preflight", "failed", error=brief(exc))
            raise
        finally:
            for g in GROUPS:
                try:
                    cleanup(g)
                    with reserve(g, bind=False):
                        pass
                    record(0, g, "release", "passed")
                except Exception as exc:
                    record(0, g, "release", "failed", error=brief(exc))
            (control() / "final-summary.txt").write_text(overview() + "\n")
        require(complete, f"See final-summary.txt for failed points or regressions (S1={runtime_status})")


if __name__ == "__main__":
    action, *argv = sys.argv[1:]
    if action.startswith("--"):
        action, argv = "run", sys.argv[1:]
    if action != "run" and os.getenv("NIGHT_RUN_TAG"):
        configure(
            os.environ["NIGHT_RUN_TAG"],
            int(os.environ["NIGHT_STEP"]),
            Path(os.environ["NIGHT_RESULTS_DIR"]),
            supplement=os.environ["NIGHT_SUPPLEMENT"] == "1",
        )
        n.initial.HEAD = Path(os.environ["NIGHT_HEAD_DIR"])
    if action in ("verify", "separate", "ais", "unit"):
        require(os.getenv("NIGHT_RUN_TAG") and BASE.is_dir(), "Run via the isolated supervisor")
    if action == "diagnose":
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
        main(argv)
    else:
        raise ValueError(action)
