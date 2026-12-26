"""Runs inside the existing PyPTO or AIPerf client image."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False))


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def launch(base, long, port, orth):
    args = base(long, port, orth)
    if not orth:
        i = args.index("--speculative-method")
        del args[i : i + 2]
        args[args.index("--mtp-draft-count") + 1] = "3"
    return args


def server(port, long, orth):
    import newtpf_phase1 as p

    args = launch(p.launch, long, port, orth)
    root = Path("/work/service")
    os.chdir(root)
    (root / "build_output").mkdir(exist_ok=True)
    cfg = json.loads(subprocess.check_output(args + ["--check-config"], text=True))
    save(Path("/work/config.json"), cfg)
    check(
        cfg["max_model_len"] == (262144 if long else 4096)
        and cfg["max_num_seqs"] == 32
        and cfg["kv_page_tokens"] == 128
        and cfg["kv_pool_tokens"]
        == cfg["kv_admission_budget_tokens"]
        == (1835008 if long else 131072)
        and cfg["mtp_draft_count"] == (0 if orth else 3)
        and cfg["max_num_batched_tokens"] == (4096 if long else 2048)
        and cfg["tp"] == 4
        and cfg["dp"] == cfg["ep"] == 1
        and not cfg.get("service_trace_file")
        and not cfg.get("simpler_device_strace")
        and (not long or cfg["prefix_cache_entries"] == 64),
        "Deployment mismatch",
    )
    os.execv(args[0], args)


async def static(folder):
    import httpx
    import bench

    x = read(folder / "case.json")
    args = SimpleNamespace(model_name="qwen38-tp4", arm=x["arm"])
    rows = x["rows"]
    async with httpx.AsyncClient(
        base_url=x["url"], trust_env=False, timeout=1500
    ) as client:
        before = await bench.counters(client, args.arm)
        rec, wall, peak = await bench.cohort(
            client, args, rows, x["concurrency"], x["max_tokens"], x["eos"], True
        )
        after = await bench.counters(client, args.arm)
    stats = {
        k: after[k] - before[k]
        for k in before
        if isinstance(before[k], (int, float)) and k in after
    }
    summary = bench.summarize(rec, wall, stats)
    save(folder / "output.json", dict(summary=summary, requests=rec, peak=peak))
    check([r["id"] for r in rec] == [r["id"] for r in rows], "request IDs differ")
    check(
        not any(
            stats.get(k)
            for k in (
                "capacity_fallbacks",
                "nonfinite_fallbacks",
                "target_replay_mismatches",
            )
        ),
        "fallback or replay mismatch",
    )
    if "fixed_output_tokens" in rows[0]:
        check(
            [r["completion_tokens"] for r in rec]
            == [r["fixed_output_tokens"] for r in rows],
            "output_len_diff != 0",
        )


def fixed(folder, exe, url):
    import blueprint

    args = SimpleNamespace(
        aiperf=exe, url=url, out=folder / "out", deployment=folder / "deployment.json"
    )
    blueprint.run(
        args,
        dict(
            prompt_corpus="coding",
            chat_extras=blueprint.CHAT,
            request_timeout_seconds=3600,
        ),
        [read(folder / "case.json")],
    )


def compare(folder, root=Path("/blueprint"), package=Path("/candidate")):
    from scripts.evidence import sha256, package_digest

    a = read(folder / "input.json")
    c = a["case"]
    point = dict(
        id=c["label"], prompt_tokens=c["isl"] + c["prefix"], output_tokens=c["osl"]
    )
    spec = dict(
        schema=1,
        deployment=dict(max_model_len=262144, max_num_seqs=32),
        workload=dict(
            performance_cases=[dict(point, concurrency=[c["concurrency"]])],
            requests_per_point=c["requests"],
            repetitions=1,
            warmup_requests=int(bool(c["prefix"])),
        ),
        performance=dict(
            baseline="mtp3",
            required_metrics=["ttft", "tpot"],
            latency_statistics=["p50", "p95"],
            max_slowdown=1.0,
        ),
    )
    save(folder / "spec.json", spec)
    for arm in ("mtp3", "orthrus"):
        m = a[arm]
        sample = dict(
            successful_requests=c["requests"],
            failed_requests=0,
            warmup_requests=int(bool(c["prefix"])),
            ttft=m["time_to_first_token"],
            tpot=m.get("inter_token_latency"),
        )
        save(
            folder / arm,
            dict(
                identity=dict(
                    spec_sha256=sha256(folder / "spec.json"),
                    package_sha256=(
                        package_digest(package) if arm == "orthrus" else None
                    ),
                ),
                engine=arm,
                workload_sha256=sha256(folder / "case.json"),
                profiling_enabled=False,
                cases=[dict(point, concurrency=c["concurrency"], rounds=[sample])],
            ),
        )
    with (folder / "comparison.json").open("w") as out:
        return subprocess.call(
            [
                sys.executable,
                str(root / "validation/performance/compare_performance.py"),
                folder / "mtp3",
                folder / "orthrus",
                "--spec",
                folder / "spec.json",
            ],
            stdout=out,
        )


if __name__ == "__main__":
    mode, *argv = sys.argv[1:]
    if mode == "server":
        server(int(argv[0]), argv[1] == "long", argv[2] != "mtp3")
    elif mode == "static":
        asyncio.run(static(Path(argv[0])))
    elif mode == "compare":
        sys.exit(compare(Path(argv[0])))
    elif mode == "fixed":
        fixed(Path(argv[0]), *argv[1:])
    else:
        raise ValueError(mode)
