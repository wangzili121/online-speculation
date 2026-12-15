"""Checked TP4 launch contract for natural-EOS, two-backend measurements."""

import argparse
import json
import os
import re
from pathlib import Path

from prepare import CONTEXT, DATASETS, OUTPUT, REVISION, digest, write_json

SHORT = ("gsm8k", "math500", "humaneval", "livecodebench", "mt-bench")
RETEST = ("livecodebench", "mt-bench", "alpaca", "arena-hard-v2", "aime25")
WIDTHS = ("w8", "w16")
LONG = ("speed", "longswe")
SUITES = ("short", "deepspec", *LONG, *WIDTHS)
# Published TP4 execution profiles. Do not silently overcommit the long KV pool.
LARGE_POOL = 1048576


def required_tokens(rows, count, output, page):
    lengths = sorted((len(r["tokens"]) + output for r in rows), reverse=True)
    return sum((n + page - 1) // page * page for n in lengths[:count])


def capacity_plan(fixture, p, counts):
    plan = {}
    for name in datasets(fixture, p, False):
        rows = fixture["rows"][name]
        for count in counts:
            required = required_tokens(rows, count, p["output"], 128)
            plan[f"{name}/c{count}"] = dict(required_tokens=required, budget=p["kv"],
                                             status="READY" if required <= p["kv"] else "SKIPPED_KV")
    return plan


def profile(suite, counts, fixture=None):
    if suite not in SUITES:
        raise ValueError(f"Expected one of {SUITES}")
    if not counts or len(set(counts)) != len(counts) or not set(counts) <= {1, 4, 8, 16, 32}:
        raise ValueError("Expected distinct C1/4/8/16/32")
    slots = max(8, max(counts))
    if slots > 8 and len(counts) != 1:
        raise ValueError("Use separate service launches for the 8, 16 and 32 slot graphs")
    short = suite not in LONG
    dual = (slots == 16 and suite != "w16") or (slots == 32 and not short)
    # Keep the asynchronous MTP3 baseline independent of the fused PyPTO graph budget.
    vllm_step = 2048 if short else 4096
    kv = CONTEXT * slots if short else (LARGE_POOL if dual or suite == "longswe" else 524288)
    if suite == "speed" and fixture and not dual:
        # Prefer the faster compact NZ bank whenever it covers the entire runnable cohort.
        if any(kv < required_tokens(rows, c, OUTPUT, 128) <= LARGE_POOL
               for rows in fixture["rows"].values() for c in counts):
            kv = LARGE_POOL
    sizes = [n for n in (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128) if n <= slots * 4]
    launch = dict(suite=suite, slots=slots, context=CONTEXT if short else 262144,
                  vllm_capture_sizes=sizes, vllm_async=True,
                  output=4096 if suite == "longswe" else OUTPUT, kv=kv,
                  step=1024 if dual else vllm_step, vllm_step=vllm_step,
                  dual=dual, cap=15 if short and not dual and suite != "w8" else 7)
    if not short:
        width = os.environ.get("LONG_VERIFY_WIDTH", "8")
        if width not in ("8", "16") or (width == "16" and dual):
            raise ValueError("Long W16 requires grouped C1/C4/C8, Dual-View supports only W8")
        launch["cap"] = int(width) - 1
    cache = os.getenv("PYPTO_ORTHRUS_CACHE_TASK_ARGS", "1")
    if cache not in ("0", "1"):
        raise ValueError("PYPTO_ORTHRUS_CACHE_TASK_ARGS must be 0 or 1")
    if cache == "0" and not dual:
        launch["cache_task_args"] = False
    if suite not in WIDTHS:
        launch["resource_audit"] = 1
    return launch


def blueprint_profile(counts, context, output, prefix):
    p = profile("speed" if context == 262144 else "short", counts)
    if p["context"] != context or (prefix and context != 262144):
        raise ValueError("Unexpected Blueprint service window")
    p.update(prefix=prefix, output=output)
    if context == 262144:
        p["kv"] = LARGE_POOL if p["dual"] else 524288
    return p


def switches(p):
    long = p["context"] == 262144
    dual = p["dual"]
    narrow = p["cap"] == 7
    prefix = p.get("prefix", False)
    if p["cap"] not in (7, 15) or (dual and not narrow):
        raise ValueError("Invalid K16 verification width")
    if dual and prefix and (not long or p["kv"] != LARGE_POOL or p["slots"] not in (16, 32)):
        raise ValueError("Dual prefix requires long C16/C32 with 1M KV")
    return dict(PYPTO_ORTHRUS_VERIFY_MAX_CANDIDATES=p["cap"],
                ORTHRUS_DUAL_VIEW=dual, ORTHRUS_DUAL_DEVICE=dual,
                ORTHRUS_DUAL_PREFIX=dual and prefix, ORTHRUS_STATIC_NZ=long,
                ORTHRUS_DEVICE_LOOP=long and not dual,
                ORTHRUS_DRAFT_BF16=long and not dual and narrow,
                PYPTO_ORTHRUS_COMPACT_BANKS=narrow and (long or dual),
                PYPTO_ORTHRUS_OVERLAP_PUBLISH=long)


def configure(source, dest, p):
    # Set the graph ABI before the launcher derives physical shapes from the cap.
    config = (source / "configs/orthrus-tp4-k16.env").read_text()
    exports = "".join(f"export {key}={int(value)}\n" for key, value in switches(p).items())
    if p["cap"] == 15 and p["context"] == CONTEXT:
        config += "\nexport PYPTO_ORTHRUS_M128_4K_PAD_C1_C2_C4=0\n"
    # ea49e5f overwrites an inherited opt-out while sourcing the profile.
    if p.get("cache_task_args") is False:
        config += "\nexport PYPTO_ORTHRUS_CACHE_TASK_ARGS=0\n"
    dest.write_text(exports + config)


def check_config(cfg, p, *, legacy_c1=False):
    expected = dict(tp=4, dp=1, ep=1, max_num_seqs=p["slots"], max_model_len=p["context"],
                    max_output_tokens=p["output"], max_num_batched_tokens=p["step"],
                    kv_admission_budget_tokens=p["kv"], kv_page_tokens=128, prefix_cache=p.get("prefix", False),
                    speculative_method="orthrus", mtp_draft_count=0)
    graph = dict(profile="k16", verify_cap=p["cap"], dual_view=p["dual"],
                 draft_split_kv=True, short_split_verify=False, rolling_kv=p["context"] != CONTEXT)
    flags = switches(p)
    graph.update(device_loop=flags["ORTHRUS_DEVICE_LOOP"], draft_bf16_wire=flags["ORTHRUS_DRAFT_BF16"],
                 dual_device=flags["ORTHRUS_DUAL_DEVICE"], dual_prefix=flags["ORTHRUS_DUAL_PREFIX"],
                 checkpoint_lane_slots=9 if flags["PYPTO_ORTHRUS_COMPACT_BANKS"] else 17,
                 cache_task_args=not p["dual"] and p.get("cache_task_args", True))
    if legacy_c1:
        if (p["suite"], p["slots"], p["context"], p["cap"]) != ("w8", 8, 4096, 7):
            raise ValueError("Unexpected legacy diagnostic profile")
        for k in ("device_loop", "draft_bf16_wire", "dual_device", "dual_prefix", "checkpoint_lane_slots"):
            if k not in cfg["orthrus"]:
                graph.pop(k)
    if flags["ORTHRUS_STATIC_NZ"]:
        graph.update(static_nz=True, extra_nz_bank=False)
    if flags["ORTHRUS_DUAL_PREFIX"]:
        expected.update(mixed_prefill_chunk_tokens=512, prefix_cache_entries=16, prefix_cache_policy="lru")
        graph.update(watermark_pages=16, partial_prefix_cow=True)
    for expected_fields, actual in ((expected, cfg), (graph, cfg["orthrus"])):
        for key, value in expected_fields.items():
            if actual.get(key) != value:
                raise ValueError(f"TP4 config {key}: expected {value}, got {actual.get(key)}")


def datasets(fixture, p, smoke):
    if p["suite"] in WIDTHS:
        return RETEST[:1] if smoke else RETEST
    if p["suite"] in ("short", "deepspec"):
        if smoke:
            return ("gsm8k", "livecodebench")
        return SHORT if p["suite"] == "short" else tuple(DATASETS)
    names = list(fixture["rows"])
    if not names or any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) for name in names):
        raise ValueError("Missing or invalid length/category names")
    return names


def check_fixture(fixture, p, counts, model, *, plan_skips=False):
    if (fixture["context"], fixture["max_tokens"]) != (p["context"], p["output"]):
        raise ValueError("Fixture context/output differs from serving profile")
    if p["suite"] not in LONG:
        if fixture["revision"] != REVISION:
            raise ValueError("Unexpected DeepSpec revision")
    elif fixture.get("suite") != p["suite"] or not fixture.get("revision") or not fixture.get("source_sha256"):
        raise ValueError("Expected a versioned long fixture with source digests")
    for name in ("config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer.json"):
        if digest((model / name).read_bytes()) != fixture["model_files"][name]:
            raise ValueError(f"Model identity mismatch for {name}")
    eos = json.loads((model / "generation_config.json").read_bytes())["eos_token_id"]
    if fixture["eos"] != ([eos] if isinstance(eos, int) else eos):
        raise ValueError("EOS mismatch")
    for name in datasets(fixture, p, False):
        rows = fixture["rows"][name]
        aime = name == "aime25" and p["suite"] not in LONG
        if p["suite"] not in LONG:
            expected = 30 if aime else 64
            if len(rows) != expected:
                raise ValueError(f"{name}: expected {expected} core prompts")
        if (not aime and len(rows) < max(counts)) or len(set(r["id"] for r in rows)) != len(rows):
            raise ValueError(f"{name}: not enough distinct requests for C{max(counts)}")
        lengths = []
        for row in rows:
            if not row["tokens"] or "fixed_output_tokens" in row:
                raise ValueError(f"{name}: expected nonempty natural-EOS inputs")
            lengths.append(len(row["tokens"]) + p["output"])
        required = required_tokens(rows, max(counts), p["output"], 128)
        if max(lengths) > p["context"] or (required > p["kv"] and not plan_skips):
            raise ValueError(f"{name}: need context {max(lengths)} and KV {required}. No truncation allowed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-c1", action="store_true")
    parser.add_argument("suite")
    parser.add_argument("counts")
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--blueprint", nargs=3, type=int, metavar=("CONTEXT", "OUTPUT", "PREFIX"))
    args = parser.parse_args()
    counts = list(map(int, args.counts.split(",")))
    if args.legacy_c1 and (args.suite != "w8" or counts != [1] or not args.check or args.blueprint):
        parser.error("Expected the original W8 C1 replay")
    if args.blueprint:
        ctx, output, prefix = args.blueprint
        p = blueprint_profile(counts, ctx, output, bool(prefix))
        if args.check:
            check_config(json.loads((args.out / "pypto-config.json").read_bytes()), p)
            print("Checked Blueprint K16 profile", p)
        else:
            configure(args.source, args.out / "core-k16.env", p)
            write_json(args.out / "core-profile.json", p)
            print(p["slots"], p["kv"], p["step"], int(p["dual"]), ",".join(map(str, p["vllm_capture_sizes"])))
        return
    path = args.out / "fixture.json" if args.check else args.fixture
    fixture = json.loads(path.read_bytes()) if path else None
    p = profile(args.suite, counts, fixture)
    if args.check and (args.out / "core-profile.json").is_file():
        if json.loads((args.out / "core-profile.json").read_bytes()) != p:
            raise ValueError("Launch and frozen fixture select different KV profiles")
    if args.preview:
        print(p)
    elif args.check:
        check_config(json.loads((args.out / "pypto-config.json").read_bytes()), p, legacy_c1=args.legacy_c1)
        check_fixture(fixture, p, counts, args.model, plan_skips=args.suite in LONG)
        if p.get("resource_audit"):
            plan = capacity_plan(fixture, p, counts)
            write_json(args.out / "kv-plan.json", plan)
            for cell, entry in plan.items():
                if entry["status"] != "READY":
                    print(cell, entry, flush=True)
        print("Checked effective K16 profile", p, flush=True)
    else:
        configure(args.source, args.out / "core-k16.env", p)
        write_json(args.out / "core-profile.json", p)
        print(p["slots"], p["context"], p["output"], p["kv"], p["step"], p["vllm_step"],
              int(p["dual"]), ",".join(map(str, p["vllm_capture_sizes"])))


if __name__ == "__main__":
    main()
