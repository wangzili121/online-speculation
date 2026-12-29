"""Isolated C64 runs. Use a private, verified copy of the evaluation package."""
import argparse
import contextlib
import os
import random
import shutil
import socket
import subprocess
import tempfile
import sys
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from c64_data import A, M, O, R, W, check, read
from c64_monitor import sample, validate
from eval_runtime import get

HERE = Path(__file__).resolve().parent
GROUPS = ("0123", "4567")
ARMS = ("mtp3", "orthrus")
BASE = W / "results/eval-step200-v3-c64"
BUNDLE = W / "article50-node8-RJyVM3"
OLD = BUNDLE / f"tools-clean-v2-{O}-step200"
ANCHOR = OLD / "replay-v2-20261228-111310"


def article():
    import article_night as a
    check(socket.gethostname().split(".")[0] == "node8", "node8 required")
    a.ROOT, a.REV, a.CLEAN = OLD, O, True
    os.environ.update(CORE_PR27="1", CORE_PR28="1", CORE_MTP_BACKEND="pypto")
    with (BUNDLE / ".campaign.lock").open("a") as lock:
        a.fcntl.flock(lock, a.fcntl.LOCK_EX | a.fcntl.LOCK_NB)
        a.node.initial.idle()
        a.check_ports()
        run = BUNDLE / "replay-c64-8e516b69-step200"
        run.mkdir(mode=0o700)
        for name in ("anchor.json", "frozen-article-requests.jsonl"):
            shutil.copyfile(ANCHOR / name, run / name)
        f = run / "frozen-article-requests.jsonl"
        check(a.node.plan.sha256(f) == read(run / "anchor.json")["frozen_sha256"]
              and len(a.lines(f)) == a.COUNT, "anchor mismatch")
        image = a.stage(run)
        a.node.HERE = HERE
        old, new = read(ANCHOR / "identity.json"), read(run / "identity.json")
        for key in ("orthrus", "mtp3", "step", "image", "rank_sha256", "input_rank_sha256"):
            check(new[key] == old[key], key)
        check((new["orthrus"], new["mtp3"], new["step"]) == (O, M, 200), "identity")
        result = a.paired(run, "4567", "C64", image)
        a.report(run)
        a.node.initial.idle()
        print("C64", result["status"], result.get("gain_pct"))
        check(result["status"] in ("passed", "review"), "article gate")


def client_image(mode, *args):
    import night
    client = Path((A / "client-pr28").read_text().strip())
    cmd = ["docker", "run", "--rm", "--pull=never", "--network=none",
           "-e", "HOME=/tmp", "-e", "HF_HUB_OFFLINE=1", "-e", "HF_DATASETS_OFFLINE=1",
           "-e", "TORCH_DEVICE_BACKEND_AUTOLOAD=0", "-v", f"{HERE}:{HERE}:ro",
           "-v", f"{A}:{A}:ro", "-v", f"{R}:{R}:ro"]
    if mode == "scan":
        root, dest, _ = args
        model = W.parent / "Qwen3.8-27B"
        for p, access in ((root, "ro"), (model, "ro"), (dest, "rw")):
            cmd.extend(["-v", f"{p}:{p}:{access}"])
    cmd += ["--entrypoint", str(client / "bin/python"), night.CLIENT_IMAGE,
            "-B", str(HERE / "c64_data.py"), mode, *map(str, args)]
    subprocess.run(cmd, check=True)


def service(night, g, profile, arm):
    return Path(tempfile.mkdtemp(prefix=arm+"-"+profile+"-", dir=night.BASE / g))


@contextlib.contextmanager
def server(night, g, profile, arm):
    folder = service(night, g, profile, arm)
    proc = None
    try:
        proc, container, url = night.boot(g, profile, arm, folder)
        cfg = read(folder / "config.json")
        check((cfg["max_queued_requests"], cfg["queue_timeout_s"], cfg["max_num_seqs"]) ==
              (128, 0, 32), "queue mismatch")
        yield folder, container, url
    finally:
        night.cleanup(g)
        if proc:
            proc.wait(timeout=60)


@contextlib.contextmanager
def attempt(night, key):
    path = night.BASE / "status" / (key + ".json")
    try:
        yield
    except Exception as exc:
        traceback.print_exc()
        night.save(path, dict(status="failed", error=type(exc).__name__))
        print("FAILED", key, type(exc).__name__, flush=True)
    else:
        night.save(path, dict(status="passed"))


def agentx(night, g):
    x = dict(next(w for w in night.PLAN["windows"] if w["group"] == g), concurrency=64)
    for arm in ARMS:
        with attempt(night, x["name"] + "/" + arm):
            with server(night, g, "long", arm) as (folder, _, url):
                dest = folder / x["name"]
                dest.mkdir()
                print("AgentX", g, arm, "C64", flush=True)
                d = night.run_profile(g, arm, x, dest, url)
                d.update(group=g, arm=arm, revision=night.PLAN[arm], training_step=200, concurrency=64)
                night.save(night.paired(g, x)[ARMS.index(arm)], d)
                print("AgentX", g, arm, round(d["tok_s"], 2), "tok/s", flush=True)
    with attempt(night, x["name"] + "/pair"):
        left, right = map(read, night.paired(g, x))
        night.save(night.BASE / "paired" / (x["name"] + ".json"),
                   dict(mtp3=left, orthrus=right, gain_pct=100*(right["tok_s"]/left["tok_s"]-1)))


def parallel(fn):
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fn, GROUPS))


def build_points(night, args):
    dest = night.BASE / "fixtures"
    dest.mkdir()
    points = []
    check(set(args.skip).isdisjoint(args.all_small), "conflicting small bucket choices")
    for suite in ("deepspec", "speed", "longswe"):
        with attempt(night, "fixtures/" + suite):
            client_image("scan", args.data, dest, suite)
            candidates = read(dest / (suite + ".json"))
            old = night.fixture(suite)
            fixture = read(old)
        if read(night.BASE / "status/fixtures" / (suite + ".json"))["status"] != "passed":
            continue
        for ds, rows in candidates.items():
            if ds == "aime25":
                continue
            with attempt(night, ds + "/fixture"):
                if suite == "deepspec":
                    check(len(rows) == (80 if ds == "mt-bench" else 128), "insufficient " + ds)
                elif len(rows) < 96:
                    if ds in args.skip:
                        continue
                    check(ds in args.all_small and len(rows) >= 64, "needs confirmation " + ds)
                reference = read(R / "night/lengths" / (ds + ".json"))
                check(night.valid_lengths(reference, fixture, night.sha256(old), ds), "old vector " + ds)
                lengths = {v[0]: v[2] for v in reference["rows"]}
                prior = {r["id"]: r["tokens"] for r in fixture["rows"][ds]}
                for row in rows:
                    if row["id"] in lengths:
                        check(prior[row["id"]] == row["tokens"], "prompt changed " + ds)
                        row["fixed_output_tokens"] = lengths[row["id"]]
                check(len({r["id"] for r in rows}) == len(rows), ds)
                point = dict(name=ds+"/c64", dataset=ds, suite=suite, rows=rows,
                             eos=fixture["eos"], cap=fixture["max_tokens"],
                             profile="short" if suite == "deepspec" else "long",
                             reused=sum("fixed_output_tokens" in r for r in rows))
                points.append(point)
    return points


def send(night, server, point, arm, rows, dest, concurrency):
    folder, container, url = server
    dest.mkdir(parents=True)
    namespace = "static-c64-" + arm + "-" + uuid.uuid4().hex
    night.save(dest / "case.json", dict(namespace=namespace, rows=rows, arm=arm,
               url=url, max_tokens=point["cap"], eos=point["eos"], concurrency=concurrency))
    cmd = ["docker", "exec", container, "/opt/orthrus-runtime/bin/python", "-B",
           "/eval/night_client.py", "static", "/work/" + str(dest.relative_to(folder))]
    before = get(url + "/metrics")
    with (dest / "client.log").open("w") as log, sample(dest, url) as queue:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=43200)
    after = get(url + "/metrics")
    validate(before, after)
    output = read(dest / "output.json")
    d = output["summary"]
    check(after["requests"]["completed"] - before["requests"]["completed"] == len(rows), "server count")
    check(d["requests"] == len(rows) and d["namespace"] == namespace and output["peak"] == concurrency,
          "incomplete cohort")
    d.update(queue, client_peak=output["peak"], http_429=0, http_5xx=0, timeouts=0)
    if arm != "ar":
        check(d["rounds"] > 0 and d["tok_s"] > 0, "missing throughput")
        if point["profile"] == "short":
            check(d["prefix_cache_hits_tokens"] == 0, "4K cache contamination")

    memory = [r.get("sampled_peak_hbm_bytes") or r.get("used_hbm_bytes")
              for r in after["tp4"]["memory"]]
    check(len(memory) == 4 and all(memory), "missing HBM")
    d.update(peak_hbm_gib=max(memory)/2**30)
    return d, output["requests"]


def freeze(night, server, point):
    rows = point["rows"]
    missing = [r for r in rows if "fixed_output_tokens" not in r]
    if missing:
        result, records = send(night, server, point, "ar", missing,
                               server[0] / point["dataset"], 1)
        for row, record in zip(missing, records):
            row["fixed_output_tokens"] = record["completion_tokens"]
    vector = [[r["id"], len(r["tokens"]), r["fixed_output_tokens"]] for r in rows]
    check(all(0 < row[2] <= point["cap"] for row in vector), "invalid output length")
    night.save(night.BASE / "lengths" / (point["dataset"] + ".json"),
               dict(rows=vector, reused=point["reused"], ar_c1=len(missing)))
    print("AR", point["dataset"], "new", len(missing), flush=True)


def synthetic(point):
    rows = point["rows"]
    long = point["profile"] == "long"
    inputs = rows[:64] if long else rows
    check(len(inputs) >= 64, "insufficient C64 inputs")
    rng = random.Random("c64/" + point["name"])
    warm = []
    for index, row in enumerate(inputs):
        tokens = [rng.randrange(1000, 12000) for _ in row["tokens"]]
        check(tokens != row["tokens"], "warmup collision")
        limit = row["fixed_output_tokens"]
        warm.append(dict(id="warm-" + str(index), tokens=tokens,
                         fixed_output_tokens=min(limit, 32) if long else limit))
    return warm


def measure(night, g, server, point, arm):
    from v3_hot import spike
    rows = point["rows"]
    warm = synthetic(point)
    folder = server[0]
    w, _ = send(night, server, point, arm, warm, folder / "synthetic" / point["name"], 64)
    check(w["output_tokens"] == sum(r["fixed_output_tokens"] for r in warm), "warmup length mismatch")
    check(w["prefix_cache_hits_tokens"] == 0, "synthetic warmup prefix hit")
    d, _ = send(night, server, point, arm, rows, folder / point["name"], 64)
    check(d["output_tokens"] == sum(r["fixed_output_tokens"] for r in rows)
          and w["namespace"] != d["namespace"], "formal workload mismatch")
    check(d["remaining_ttft_ms_mean"] is not None, "missing remaining TTFT")
    d["first_batch_spike"] = spike(d)
    if d["first_batch_spike"]:
        print("REVIEW first batch TTFT", g, arm, point["name"], flush=True)
    d.update(group=g, arm=arm, revision=night.PLAN[arm], training_step=200, concurrency=64,
             warmup_namespace=w["namespace"], warmup=w,
             lengths=night.sha256(night.BASE / "lengths" / (point["dataset"] + ".json")))
    night.save(night.paired(g, dict(point, arms=ARMS))[ARMS.index(arm)], d)
    print("C64", g, arm, point["name"], round(d["tok_s"],2), flush=True)


def static(night, args):
    points = build_points(night, args)
    assignments = {g: [] for g in GROUPS}
    cost = dict.fromkeys(GROUPS, 0)
    def weight(p):
        return sum(len(r["tokens"]) + p["cap"] for r in p["rows"])
    for point in sorted(points, key=weight, reverse=True):
        g = min(GROUPS, key=cost.get)
        assignments[g].append(point)
        cost[g] += weight(point)
    night.save(night.BASE / "manifest.json", dict(orthrus=O, mtp3=M, step=200,
        groups={g:[p["name"] for p in values] for g,values in assignments.items()},
        skip=args.skip + ["aime25"], samples={p["dataset"]:len(p["rows"]) for p in points}))
    def lane(g):
        with attempt(night, g), night.reserve(g):
            for profile in ("short", "long"):
                jobs = [p for p in assignments[g] if p["profile"] == profile]
                if not jobs:
                    continue
                run_batch(night, g, profile, "ar", jobs)
                ready = [p for p in jobs if (night.BASE / "lengths" / (p["dataset"] + ".json")).exists()]
                for arm in ARMS:
                    run_batch(night, g, profile, arm, ready)
                for p in ready:
                    with attempt(night, p["dataset"] + "/pair"):
                        left, right = map(read, night.paired(g, dict(p, arms=ARMS)))
                        check(all(left[k] == right[k] for k in ("lengths", "requests", "output_tokens")),
                              "pair mismatch")
                        review = any(d["first_batch_spike"] for d in (left, right))
                        night.save(night.BASE / "paired" / (p["dataset"] + ".json"),
                                   dict(mtp3=left, orthrus=right, status="review" if review else "passed",
                                        gain_pct=100*(right["tok_s"]/left["tok_s"]-1)))
    parallel(lane)


def run_batch(night, g, profile, arm, jobs):
    # Keep a healthy service resident. Discard it after a failed measurement.
    with attempt(night, g + "/" + profile + "/" + arm), contextlib.ExitStack() as stack:
        active = None
        for point in jobs:
            with attempt(night, point["dataset"] + "/" + arm):
                if active is None:
                    active = stack.enter_context(server(night, g, profile, arm))
                try:
                    if arm == "ar":
                        freeze(night, active, point)
                    else:
                        measure(night, g, active, point, arm)
                except Exception:
                    active = None
                    stack.close()
                    raise


def overnight(args):
    # The exit of AgentX releases the stage. Static independently checks locks and devices.
    codes = {}
    for stage in ("agentx", "static"):
        cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), stage]
        if stage == "static":
            cmd += ["--data", str(args.data), "--all-small", *args.all_small, "--skip", *args.skip]
        try:
            with (HERE.parent / (stage + ".log")).open("x") as log:
                codes[stage] = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        except OSError:
            traceback.print_exc()
            codes[stage] = 1
        print(stage, "exit", codes[stage], flush=True)
    return int(any(codes.values()))


def node7(mode, args):
    import night
    import v3_hot as hot
    check(socket.gethostname().split(".")[0] == "node7", "node7 required")
    with contextlib.ExitStack() as stack:
        for p in (R / ".campaign.lock", R / ".night.lock", BASE.parent / ".c64.lock"):
            if p.exists() or p.name == ".c64.lock":
                stack.enter_context(locked(p))
        hot.preflight(c64=True)
        hot.idle()
        check(night is hot.night, "wrong evaluator")
        night.HERE = HERE
        night.n.HERE = HERE
        os.environ.update(NIGHT_C64="1", GIT_OPTIONAL_LOCKS="0")
        night.BASE = BASE / mode
        night.BASE.mkdir(parents=True, mode=0o700, exist_ok=False)
        for g in GROUPS:
            (night.BASE / g).mkdir()
        if mode == "agentx":
            client_image("agentx")
            def lane(g):
                with attempt(night, g), night.reserve(g):
                    agentx(night, g)
            parallel(lane)
        else:
            static(night, args)
        hot.unchanged()
        hot.idle()
        failures = [str(p.relative_to(night.BASE / "status")) for p in (night.BASE / "status").rglob("*.json")
                    if read(p)["status"] == "failed"]
        review = [p.stem for p in (night.BASE / "paired").glob("*.json") if read(p).get("status") == "review"]
        status = "partial" if failures else "review" if review else "passed"
        night.save(night.BASE / "complete.json", dict(mode=mode, orthrus=O, mtp3=M, step=200,
                   status=status, failures=failures, review=review))
        print(mode, "complete", "failed", len(failures), flush=True)
        return int(bool(failures))


@contextlib.contextmanager
def locked(p):
    import fcntl
    with p.open("rb" if p.exists() else "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("agentx", "article", "static", "overnight"))
    parser.add_argument("--data", default=W / "data", type=Path)
    parser.add_argument("--all-small", nargs="*", default=[])
    parser.add_argument("--skip", nargs="*", default=[])
    args = parser.parse_args()
    if args.mode == "article":
        article()
    elif args.mode == "overnight":
        return overnight(args)
    else:
        return node7(args.mode, args)


if __name__ == "__main__":
    sys.exit(main())
