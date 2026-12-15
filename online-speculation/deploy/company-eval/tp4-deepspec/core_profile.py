"""Checked TP4 launch contract for natural-EOS, two-backend measurements."""

import argparse
import json
import re
from pathlib import Path

from prepare import CONTEXT, OUTPUT, REVISION, digest, write_json

SHORT = ("gsm8k", "math500", "humaneval", "livecodebench", "mt-bench")
RETEST = ("livecodebench", "mt-bench", "alpaca", "arena-hard-v2", "aime25")
WIDTHS = ("w8", "w16")
SUITES = ("short", "speed", "longswe", *WIDTHS)


def profile(suite, counts):
    if suite not in SUITES:
        raise ValueError(f"Expected one of {SUITES}")
    if not counts or len(set(counts)) != len(counts) or not set(counts) <= {1, 4, 8, 16, 32}:
        raise ValueError("Expected distinct C1/4/8/16/32")
    slots = max(8, max(counts))
    if slots > 8 and len(counts) != 1:
        raise ValueError("Use separate service launches for the 8, 16 and 32 slot graphs")
    if suite == "longswe" and max(counts) > 4:
        raise ValueError("Core LongSWE uses C1/4")
    short = suite == "short" or suite in WIDTHS
    dual = (slots == 16 and suite != "w16") or (slots == 32 and not short)
    # Keep the asynchronous MTP3 baseline independent of the fused PyPTO graph budget.
    vllm_step = 2048 if short else 4096
    kv = CONTEXT * slots if short else (1048576 if dual or suite == "longswe" else 524288)
    sizes = [n for n in (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128) if n <= slots * 4]
    return dict(suite=suite, slots=slots, context=CONTEXT if short else 262144,
                vllm_capture_sizes=sizes, vllm_async=True,
                output=4096 if suite == "longswe" else OUTPUT, kv=kv,
                step=1024 if dual else vllm_step, vllm_step=vllm_step,
                dual=dual, cap=15 if short and not dual and suite != "w8" else 7)


def configure(source, dest, p):
    # ffebc0f pins W8 in its env file even on the native W16 graph.
    # Mount a run-local config. Do not patch any service or kernel sources.
    config = (source / "configs/orthrus-tp4-k16.env").read_text()
    if p["cap"] == 15:
        if p["dual"] or p["context"] != CONTEXT:
            raise ValueError("Full width requires grouped native 4K")
        config += """
export PYPTO_ORTHRUS_VERIFY_MAX_CANDIDATES=15
export PYPTO_ORTHRUS_M128_PHYSICAL_M64_VERIFY=0
export PYPTO_ORTHRUS_M128_4K_PAD_C1_C2_C4=0
"""
    dest.write_text(config)


def check_config(cfg, p):
    expected = dict(tp=4, dp=1, ep=1, max_num_seqs=p["slots"], max_model_len=p["context"],
                    max_output_tokens=p["output"], max_num_batched_tokens=p["step"],
                    kv_admission_budget_tokens=p["kv"], kv_page_tokens=128, prefix_cache=False,
                    speculative_method="orthrus", mtp_draft_count=0)
    graph = dict(profile="k16", verify_cap=p["cap"], dual_view=p["dual"],
                 draft_split_kv=True, short_split_verify=False, rolling_kv=p["context"] != CONTEXT)
    for expected_fields, actual in ((expected, cfg), (graph, cfg["orthrus"])):
        for key, value in expected_fields.items():
            if actual.get(key) != value:
                raise ValueError(f"TP4 config {key}: expected {value}, got {actual.get(key)}")


def datasets(fixture, p, smoke):
    if p["suite"] in WIDTHS:
        return RETEST[:1] if smoke else RETEST
    if p["suite"] == "short":
        return ("gsm8k", "livecodebench") if smoke else SHORT
    names = list(fixture["rows"])
    if not names or any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) for name in names):
        raise ValueError("Missing or invalid length/category names")
    return names


def check_fixture(fixture, p, counts, model):
    if (fixture["context"], fixture["max_tokens"]) != (p["context"], p["output"]):
        raise ValueError("Fixture context/output differs from serving profile")
    if p["suite"] == "short" or p["suite"] in WIDTHS:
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
        aime = p["suite"] in WIDTHS and name == "aime25"
        if p["suite"] == "short" or p["suite"] in WIDTHS:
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
        required = sum((n + 127) // 128 * 128 for n in sorted(lengths, reverse=True)[:max(counts)])
        if max(lengths) > p["context"] or required > p["kv"]:
            raise ValueError(f"{name}: need context {max(lengths)} and KV {required}. No truncation allowed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite")
    parser.add_argument("counts")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    counts = list(map(int, args.counts.split(",")))
    p = profile(args.suite, counts)
    if args.preview:
        print(p)
    elif args.check:
        check_config(json.loads((args.out / "pypto-config.json").read_bytes()), p)
        check_fixture(json.loads((args.out / "fixture.json").read_bytes()), p, counts, args.model)
        print("Checked effective K16 profile", p, flush=True)
    else:
        configure(args.source, args.out / "core-k16.env", p)
        write_json(args.out / "core-profile.json", p)
        print(p["slots"], p["context"], p["output"], p["kv"], p["step"], p["vllm_step"],
              int(p["dual"]), ",".join(map(str, p["vllm_capture_sizes"])))


if __name__ == "__main__":
    main()
