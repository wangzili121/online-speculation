"""Checked TP4 launch contract for natural-EOS, two-backend measurements."""

import argparse
import json
import os
import re
from pathlib import Path

import native_mtp

from prepare import CONTEXT, DATASETS, OUTPUT, REVISION, digest, write_json

SHORT = ("gsm8k", "math500", "humaneval", "livecodebench", "mt-bench")
RETEST = ("livecodebench", "mt-bench", "alpaca", "arena-hard-v2", "aime25")
WIDTHS = ("w8", "w16")
LONG = ("speed", "longswe")
LOW_ACCEPT = RETEST[:-1]
SUITES = ("short", "deepspec", "deepspec-w8", *LONG, *WIDTHS)
# Published TP4 execution profiles. Do not silently overcommit the long KV pool.
LARGE_POOL = 1048576
LONG_POOLS = (532480, LARGE_POOL, 1056768)


def required_tokens(rows, count, output, page):
    lengths = sorted((len(r["tokens"]) + r.get("fixed_output_tokens", output) for r in rows), reverse=True)
    return sum((n + page - 1) // page * page for n in lengths[:count])


def capacity_plan(fixture, p, counts):
    plan = {}
    for name in datasets(fixture, p, False):
        rows = fixture["rows"][name]
        for count in counts:
            required = required_tokens(rows, count, p["output"], 128)
            plan[f"{name}/c{count}"] = dict(required_tokens=required, budget=p["kv"],
                                             status="READY" if len(rows) >= count and required <= p["kv"] else "SKIPPED_KV")
            cell = plan[f"{name}/c{count}"]
            if cell["status"] != "READY":
                cell["reason"] = "insufficient prompts" if len(rows) < count else "PyPTO KV budget"
    requested = os.getenv("CORE_CELLS", "")
    if requested:
        cells = requested.split(",")
        if len(cells) != len(set(cells)) or not set(cells) <= plan.keys():
            raise ValueError("Invalid requested benchmark cells")
        plan = {key: value for key, value in plan.items() if key in cells}
    return plan


def profile(suite, counts, fixture=None):
    if suite not in SUITES:
        raise ValueError(f"Expected one of {SUITES}")
    if not counts or len(set(counts)) != len(counts) or not set(counts) <= {1, 2, 4, 8, 16, 32}:
        raise ValueError("Expected distinct C1/2/4/8/16/32")
    ultimate = os.getenv("CORE_ULTIMATE") == "1"
    slots = 32 if ultimate else max(8, max(counts))
    if not ultimate and slots > 8 and len(counts) != 1:
        raise ValueError("Use separate service launches for the 8, 16 and 32 slot graphs")
    short = suite not in LONG
    dual = slots >= 16 and suite != "w16"
    if os.getenv("CORE_GROUPED_CLOSED", "0") == "1":
        if suite not in ("deepspec", *LONG) or slots < 16:
            raise ValueError("Grouped closed-loop requires C16/C32")
        dual = False
    if suite == "deepspec-w8" and dual:
        raise ValueError("Use the main DeepSpec Dual-View arm at C16/C32")
    vllm_step = 2048 if short else 4096
    output = 4096 if suite == "longswe" else OUTPUT
    kv = CONTEXT * slots if short else (LARGE_POOL if dual else LONG_POOLS[0])
    if not short and fixture:
        choices = (LARGE_POOL,) if slots > 8 else LONG_POOLS if max(counts) == 8 else LONG_POOLS[:2]
        if os.getenv("CORE_PR28_RING_FIX") == "1" and not dual and slots == 8 and max(counts) == 8:
            # The compact heap was validated with a 1,638,400-token pool. Only
            # expand both backends when the frozen cohort exceeds the old ceiling.
            choices = (*choices, 1638400)
        demands = [required_tokens(rows, c, output, 128)
                   for rows in fixture["rows"].values() for c in counts if len(rows) >= c]
        # Choose the smallest pool covering all cohorts that can fit.
        demand = max((n for n in demands if n <= choices[-1]), default=0)
        kv = next(n for n in choices if demand <= n)
    if ultimate:
        kv = min(1835008, (CONTEXT if short else 262144) * slots)
    sizes = [n for n in (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128) if n <= slots * 4]
    launch = dict(suite=suite, slots=slots, context=CONTEXT if short else 262144,
                  vllm_capture_sizes=sizes, vllm_async=True,
                  output=output, kv=kv,
                  step=1024 if dual else vllm_step, vllm_step=vllm_step,
                  dual=dual, cap=15 if short and not dual and suite not in ("w8", "deepspec-w8") else 7)
    if suite == "deepspec" and not dual:
        launch["cap"] = int(os.environ.get("DEEPSPEC_VERIFY_WIDTH", "16")) - 1
        if launch["cap"] not in (7, 15):
            raise ValueError("DeepSpec expects W8 or W16")
    if not short:
        width = os.environ.get("LONG_VERIFY_WIDTH", "8")
        if width not in ("8", "16") or (width == "16" and dual):
            raise ValueError("Long W16 requires grouped C1/C4/C8, Dual-View supports only W8")
        launch["cap"] = int(width) - 1
    window = os.getenv("CORE_DRAFT_WINDOW_TOKENS", "0")
    if window not in ("0", "8192", "16384") or (window != "0" and (short or dual)):
        raise ValueError("Draft window requires a long closed-loop profile")
    if window != "0":
        launch["draft_window_tokens"] = int(window)
    policy = os.getenv("CORE_DRAFT_WINDOW_POLICY", "tail")
    if policy not in ("tail", "mean") or (policy == "mean" and (window != "8192" or (slots != 8 and os.getenv("CORE_PR28") != "1"))):
        raise ValueError("Mean policy requires an 8192-token window and eight slots")
    if policy != "tail":
        launch["draft_window_policy"] = policy
    if os.getenv("CORE_PAGED_HISTORY_NZ", "0") == "1":
        if short:
            raise ValueError("Paged history NZ is a long-context option")
        launch["paged_history_nz"] = True
    cache = os.getenv("PYPTO_ORTHRUS_CACHE_TASK_ARGS", "1")
    if cache not in ("0", "1"):
        raise ValueError("PYPTO_ORTHRUS_CACHE_TASK_ARGS must be 0 or 1")
    if cache == "0":
        launch["cache_task_args"] = False
    if os.getenv("CORE_PR28_RING_FIX") == "1" and not short and not dual:
        launch.update(compact_heap=True, reserve_prefill=False)
    if os.getenv("CORE_DYNAMIC_QUICK") == "1" or ultimate:
        launch.update(dynamic_block=True, entropy_wave_packing=True)
    if ultimate:
        if dual:
            raise ValueError("Ultimate profile requires grouped closed-loop")
        if not short:
            launch.update(compact_heap=True, sharded_embedding=True, reserve_prefill=False)
        launch["matched_native_both"] = os.getenv("CORE_ULTIMATE_MATCHED") == "1"
    if os.getenv("CORE_WAVE5_PAIR") == "1":
        launch["paired_kv_pool"] = True
    if native_mtp.enabled():
        launch["mtp_backend"] = "pypto"
        launch["mtp_flags"] = native_mtp.flags(slots, launch["step"])
    if suite not in WIDTHS:
        launch["resource_audit"] = 1
    return launch


def blueprint_profile(counts, context, output, prefix, *, agentx_width=8):
    if agentx_width not in (8, 16):
        raise ValueError("Expected AgentX W8 or W16")
    server_slots = os.getenv("CORE_AGENTX_SERVER_SLOTS")
    if server_slots:
        if (os.getenv("CORE_PR28") != "1" or context != 262144 or not prefix
                or server_slots not in ("8", "32") or not counts or max(counts) > 32):
            raise ValueError("Explicit AgentX server slots require a PR28 256K prefix-cached 8/32-slot profile")
        if server_slots == "8" and os.getenv("CORE_PR28_AGENTX_FIXED") != "1":
            raise ValueError("Eight-slot C32 AgentX is supported only for the repaired Orthrus profile")
        # Client tree concurrency and service admission capacity are independent.
        counts = (int(server_slots),)
    if agentx_width == 16 and (context != 262144 or not prefix or
            (max(counts) > 8 and os.getenv("CORE_GROUPED_CLOSED", "0") != "1")):
        raise ValueError("AgentX W16 requires a long prefix-cached service with at most 8 slots")
    p = profile("speed" if context == 262144 else "short", counts)
    if p["context"] != context or (prefix and context != 262144):
        raise ValueError("Unexpected Blueprint service window")
    p.update(prefix=prefix, output=output, blueprint=True)
    if agentx_width == 16:
        p["cap"] = 15
    if context == 262144:
        p["kv"] = LARGE_POOL if p["slots"] > 8 else 524288
    if os.getenv("CORE_PR28") == "1" and os.getenv("CORE_AGENTX_KV_BUDGET"):
        kv = int(os.environ["CORE_AGENTX_KV_BUDGET"])
        if context != 262144 or not prefix or kv % 128 or not context <= kv <= context * p["slots"]:
            raise ValueError("Invalid explicit AgentX KV capacity")
        p["kv"] = kv
        p["prefix_entries"] = 64
    if os.getenv("CORE_PR28_AGENTX_FIXED") == "1":
        allowed_kv = (1638400, 1703936) if (server_slots == "8" and os.getenv("CORE_PR28_AGENTX_DUAL_F616") == "1") else (1638400,)
        if os.getenv("CORE_ULTIMATE") == "1":
            allowed_kv = (1835008,)
        if p["kv"] not in allowed_kv or (p["slots"], p["context"], p["step"], p["dual"], p["cap"],
                p.get("draft_window_tokens"), p.get("draft_window_policy"), p.get("prefix_entries"),
                p.get("paged_history_nz")) != (int(server_slots or "32"), 262144, 4096, False, 15, 8192, "mean", 64, True):
            raise ValueError("Expected the validated de2fd45 AgentX compact-heap profile")
        p["compact_heap"] = True
        if os.getenv("CORE_ULTIMATE") != "1":
            p["reserve_prefill"] = False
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
    device_loop = not dual and (long or not p.get("blueprint"))
    return dict(PYPTO_ORTHRUS_VERIFY_MAX_CANDIDATES=p["cap"],
                ORTHRUS_DUAL_VIEW=dual, ORTHRUS_DUAL_DEVICE=False,
                ORTHRUS_DUAL_WIDE=False, ORTHRUS_DUAL_DRAFT_BF16=dual,
                ORTHRUS_DUAL_PREFIX=dual and prefix, ORTHRUS_STATIC_NZ=long,
                ORTHRUS_DEVICE_LOOP=device_loop, ORTHRUS_SHORT4_M64=device_loop and not long,
                ORTHRUS_DRAFT_BF16=device_loop and (not long or narrow),
                PYPTO_ORTHRUS_COMPACT_BANKS=narrow and (long or dual),
                PYPTO_ORTHRUS_CACHE_TASK_ARGS=(not dual or not long) and p.get("cache_task_args", True),
                PYPTO_ORTHRUS_OVERLAP_PUBLISH=True)


def check_config(cfg, p, *, legacy_c1=False):
    expected = dict(tp=4, dp=1, ep=1, max_num_seqs=p["slots"], max_model_len=p["context"],
                    max_output_tokens=p["output"], max_num_batched_tokens=p["step"],
                    kv_admission_budget_tokens=p["kv"], kv_page_tokens=128, prefix_cache=p.get("prefix", False),
                    mtp_draft_count=0)
    if not legacy_c1:
        if p.get("paired_kv_pool"):
            expected["kv_pool_tokens"] = p["kv"]
        graph = dict(block_size=16, verify_max_candidates=p["cap"], dual_view=p["dual"],
                     short_split_verify=p["context"] == CONTEXT and not p["dual"])
        if p.get("draft_window_tokens"):
            graph["draft_window_tokens"] = p["draft_window_tokens"]
        elif "draft_window_tokens" in cfg["orthrus"]:
            graph["draft_window_tokens"] = 0
        if p.get("draft_window_policy") or "draft_window_policy" in cfg["orthrus"]:
            graph["draft_window_policy"] = p.get("draft_window_policy", "tail")
        if p.get("prefix_entries"):
            expected.update(prefix_cache_entries=p["prefix_entries"], prefix_cache_policy="lru")
        if "compact_heap" in p:
            graph["compact_heap"] = p["compact_heap"]
            if "reserve_prefill" in p:
                graph["reserve_prefill"] = p["reserve_prefill"]
        if p.get("sharded_embedding"):
            graph["sharded_embedding"] = True
        if p.get("dynamic_block"):
            graph.update(dynamic_block=True, entropy_wave_packing=True, dynamic_widths=[4, 8, 16])
        if p.get("prefix") and p["dual"]:
            expected.update(mixed_prefill_chunk_tokens=512, prefix_cache_policy="lru")
        for expected_fields, actual in ((expected, cfg), (graph, cfg["orthrus"])):
            for key, value in expected_fields.items():
                if actual.get(key) != value:
                    raise ValueError(f"TP4 config {key}: expected {value}, got {actual.get(key)}")
        return
    graph = dict(profile="k16", verify_cap=p["cap"], dual_view=p["dual"],
                 draft_split_kv=True, short_split_verify=False, rolling_kv=p["context"] != CONTEXT)
    flags = switches(p)
    graph.update(device_loop=flags["ORTHRUS_DEVICE_LOOP"], draft_bf16_wire=flags["ORTHRUS_DRAFT_BF16"],
                 dual_device=flags["ORTHRUS_DUAL_DEVICE"], dual_prefix=flags["ORTHRUS_DUAL_PREFIX"],
                 checkpoint_lane_slots=9 if flags["PYPTO_ORTHRUS_COMPACT_BANKS"] else 17,
                 cache_task_args=flags["PYPTO_ORTHRUS_CACHE_TASK_ARGS"],
                 short4_m64=flags["ORTHRUS_SHORT4_M64"], dual_draft_bf16=flags["ORTHRUS_DUAL_DRAFT_BF16"])
    if cfg["orthrus"].get("dual_wide", False):
        raise ValueError("Expected narrow Dual-View")
    if legacy_c1:
        if (p["suite"], p["slots"], p["context"], p["cap"]) != ("w8", 8, 4096, 7):
            raise ValueError("Unexpected legacy diagnostic profile")
        graph.update(device_loop=False, draft_bf16_wire=False, short4_m64=False)
        for k in ("device_loop", "draft_bf16_wire", "dual_device", "dual_prefix", "checkpoint_lane_slots",
                  "short4_m64", "dual_draft_bf16"):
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
    if p["suite"] == "deepspec-w8":
        return LOW_ACCEPT[:1] if smoke else LOW_ACCEPT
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
        aime = name == "aime25"
        if p["suite"] not in LONG:
            expected = 30 if aime else 64
            if len(rows) != expected:
                raise ValueError(f"{name}: expected {expected} core prompts")
        if not rows or len(set(r["id"] for r in rows)) != len(rows):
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
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--agentx-width", type=int, default=8, choices=(8, 16))
    parser.add_argument("--blueprint", nargs=3, type=int, metavar=("CONTEXT", "OUTPUT", "PREFIX"))
    args = parser.parse_args()
    counts = list(map(int, args.counts.split(",")))
    if args.legacy_c1 and (args.suite != "w8" or counts != [1] or not args.check or args.blueprint):
        parser.error("Expected the original W8 C1 replay")
    if args.blueprint:
        ctx, output, prefix = args.blueprint
        p = blueprint_profile(counts, ctx, output, bool(prefix), agentx_width=args.agentx_width)
        if args.check:
            check_config(json.loads((args.out / "pypto-config.json").read_bytes()), p)
            print("Checked Blueprint K16 profile", p)
        else:
            write_json(args.out / "core-profile.json", p)
            print(p["slots"], p["kv"], p["step"], int(p["dual"]), ",".join(map(str, p["vllm_capture_sizes"])), p["cap"])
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
        write_json(args.out / "core-profile.json", p)
        print(p["slots"], p["context"], p["output"], p["kv"], p["step"], p["vllm_step"],
              int(p["dual"]), ",".join(map(str, p["vllm_capture_sizes"])), p["cap"])


if __name__ == "__main__":
    main()
