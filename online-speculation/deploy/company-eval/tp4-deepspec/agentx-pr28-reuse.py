"""Check the formal PR28 AgentX baseline before reusing it for an Orthrus-only campaign."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import socket

from blueprint import AGENTX_DATASET, CHAT, TOKENIZER, read_json
import native_mtp

PR28 = "27b5d34e7ba4cc5dcc472c8e8fd0e436c82d43bf"
DE2 = "de2fd45cd5fd32b4d3c26e525f8407d5d0cfc585"
PREFIX_FIX = "c886ad82e1039bf335ec6a574c246b861f2aa0bf"
RESERVE_FIX = "37467806b838722a0897eb27a6a8b7e13b8dd2b8"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command_options(command, concurrency):
    expected = {
        "--scenario": "inferencex-agentx-mvp",
        "--public-dataset": AGENTX_DATASET,
        "--concurrency": str(concurrency),
        "--benchmark-duration": "1800",
        "--random-seed": "20260707",
        "--max-context-length": "262144",
        "--cache-bust": "first_turn_prefix",
        "--tokenizer": TOKENIZER,
        "--endpoint-type": "chat",
        "--model": "qwen38-tp4",
    }
    for key, value in expected.items():
        if key not in command or command[command.index(key) + 1] != value:
            raise ValueError(f"Unexpected AgentX {key}: expected {value}")
    if json.loads(command[command.index("--extra-inputs") + 1]) != CHAT:
        raise ValueError("AgentX chat inputs differ")
    if "--unsafe-override" in command or "--streaming" not in command or "--use-server-token-count" not in command:
        raise ValueError("Expected formal AgentX scenario")
    return [arg for i, arg in enumerate(command[1:], 1)
            if arg not in ("--url", "--artifact-dir")
            and command[i - 1] not in ("--url", "--artifact-dir")]


def verify_formal(arm, concurrency):
    cell = arm / f"c{concurrency}"
    receipt = read_json(cell / "validation.json")
    if (receipt.get("valid") is not True or receipt.get("submission_valid") is not True
            or receipt.get("returncode") != 0 or not receipt.get("completed")):
        raise ValueError(f"AgentX cell is not a completed formal result: {cell}")
    return command_options(read_json(cell / "command.json"), concurrency)


def verify_baseline(root, trace, model, concurrency):
    parent = root / f"formal-c{concurrency}"
    arm = parent / "mtp3"
    deployment = read_json(arm / "deployment.json")
    expected = dict(arm="mtp3", host=socket.gethostname(), physical_cards=[4, 5, 6, 7],
                    tp=4, dp=1, pd_mode="pd-hybrid", model_context=262144, max_active=32,
                    prefix_cache=True, step_budget=4096, pypto_kv_admission_tokens=1835008,
                    model_index_sha256=digest(model / "model.safetensors.index.json"),
                    tokenizer_sha256=digest(model / "tokenizer.json"),
                    mtp_flags=native_mtp.flags(32, 4096))
    if any(deployment.get(key) != value for key, value in expected.items()):
        raise ValueError(f"PR28 AgentX baseline deployment mismatch: {arm}")
    if not deployment["software"].startswith(PR28 + "/"):
        raise ValueError("Expected PR28 MTP3 source revision")
    cfg = read_json(parent / "mtp3-run" / "mtp3-config.json")
    expected_config = dict(max_num_seqs=32, max_model_len=262144, max_num_batched_tokens=4096,
                           kv_pool_tokens=1835008, kv_admission_budget_tokens=1835008,
                           kv_page_tokens=128, prefix_cache=True, prefix_cache_entries=64,
                           prefix_cache_policy="lru", mtp_draft_count=3)
    if any(cfg.get(key) != value for key, value in expected_config.items()):
        raise ValueError(f"PR28 AgentX baseline configuration mismatch: {arm}")
    if read_json(arm / "trace.json") != read_json(trace):
        raise ValueError(f"AgentX trace differs: {arm}")
    return verify_formal(arm, concurrency)


def verify_orth_reference(root, trace, model, *, slots=32, revision=DE2):
    arm = root / "formal-c32/orthrus"
    deployment = read_json(arm / "deployment.json")
    expected = dict(arm="orthrus", host=socket.gethostname(), physical_cards=[4, 5, 6, 7],
                    tp=4, dp=1, model_context=262144, max_active=slots, prefix_cache=True,
                    step_budget=4096, pypto_kv_admission_tokens=1638400,
                    model_index_sha256=digest(model / "model.safetensors.index.json"),
                    tokenizer_sha256=digest(model / "tokenizer.json"))
    graph = deployment["orthrus_config"]
    expected_graph = dict(block_size=16, verify_max_candidates=15, dual_view=False,
                          draft_window_tokens=8192, draft_window_policy="mean",
                          compact_heap=True, reserve_prefill=False)
    if (any(deployment.get(k) != v for k, v in expected.items())
            or any(graph.get(k) != v for k, v in expected_graph.items())
            or not deployment["software"].startswith(revision + "/")
            or read_json(arm / "trace.json") != read_json(trace)):
        raise ValueError(f"Previous {slots}-slot {revision[:7]} Orthrus reference does not match: {arm}")
    return deployment, verify_formal(arm, 32)


def check_slot_ablation(reference, actual, *, slots=8, revision=DE2):
    fields = ("host", "physical_cards", "tp", "dp", "pd_mode", "model_context", "prefix_cache",
              "step_budget", "pypto_kv_admission_tokens", "model_index_sha256", "tokenizer_sha256", "head_sha256")
    # Physical scratch pages and per-slot capacity follow the slot count by design.
    derived = {"pool_pages", "kv_bytes_per_rank", "cold_tokens_per_slot_at_capacity"}
    graph = lambda deployment: {k: v for k, v in deployment["orthrus_config"].items() if k not in derived}
    expected_software = [revision, *reference["software"].split("/")[1:3]]
    if (actual.get("max_active") != slots
            or any(reference.get(k) != actual.get(k) for k in fields)
            or graph(reference) != graph(actual)
            or expected_software != actual["software"].split("/")[:3]):
        raise ValueError("Orthrus comparison changed more than the intended source revision and/or slot count")
    before, after = reference.get("effective_config"), actual.get("effective_config")
    if before and after:
        checked_fields = ("max_model_len", "max_output_tokens", "kv_pool_tokens",
                          "kv_admission_budget_tokens", "kv_page_tokens", "max_num_batched_tokens",
                          "mixed_prefill_chunk_tokens", "prefix_cache_entries", "prefix_cache_policy")
        if any(before.get(k) != after.get(k) for k in checked_fields):
            raise ValueError("Orthrus slot ablation changed additional effective serving parameters")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--orth-reference", type=Path)
    parser.add_argument("--slots8-reference", type=Path)
    parser.add_argument("--c886-reference", type=Path)
    parser.add_argument("--reserve-reference", type=Path)
    parser.add_argument("--next-revision")
    parser.add_argument("--concurrency", type=int, choices=(32, 16))
    args = parser.parse_args()
    if args.slots8_reference and not args.orth_reference:
        parser.error("--slots8-reference requires --orth-reference")
    if args.c886_reference and not args.slots8_reference:
        parser.error("--c886-reference requires both de2fd45 references")
    if args.reserve_reference or args.next_revision:
        if not args.c886_reference or not args.reserve_reference or not re.fullmatch(r"[0-9a-f]{40}", args.next_revision or ""):
            parser.error("Opening a new formal revision requires the 3746780 reference and a full commit hash")
    reference = None
    if args.orth_reference:
        if args.concurrency != 32:
            parser.error("--orth-reference requires C32 client concurrency")
        reference, reference_command = verify_orth_reference(args.orth_reference, args.trace, args.model)
        print("Verified previous de2fd45 C32 / 32-slot Orthrus reference")
        if args.slots8_reference:
            eight, eight_command = verify_orth_reference(args.slots8_reference, args.trace, args.model, slots=8)
            check_slot_ablation(reference, eight)
            if eight_command != reference_command:
                raise ValueError("The previous Orthrus runs used different AgentX invocation settings")
            for root in (args.orth_reference, args.slots8_reference):
                if (root / "formal-c32/mtp3").resolve() != (args.baseline / "formal-c32/mtp3").resolve():
                    raise ValueError("Previous Orthrus campaign used a different MTP3 baseline")
            print("Verified previous de2fd45 C32 / 8-slot Orthrus reference")
        if args.c886_reference:
            prior, prior_command = verify_orth_reference(args.c886_reference, args.trace, args.model, revision=PREFIX_FIX)
            check_slot_ablation(reference, prior, slots=32, revision=PREFIX_FIX)
            if (prior_command != reference_command or
                    (args.c886_reference / "formal-c32/mtp3").resolve() != (args.baseline / "formal-c32/mtp3").resolve()):
                raise ValueError("The c886ad8 reference used a different AgentX invocation or MTP3 baseline")
            print("Verified previous c886ad8 C32 / 32-slot Orthrus reference")
        if args.reserve_reference:
            prior, prior_command = verify_orth_reference(args.reserve_reference, args.trace, args.model, revision=RESERVE_FIX)
            check_slot_ablation(reference, prior, slots=32, revision=RESERVE_FIX)
            if (prior_command != reference_command or
                    (args.reserve_reference / "formal-c32/mtp3").resolve() != (args.baseline / "formal-c32/mtp3").resolve()):
                raise ValueError("The 3746780 reference used a different AgentX invocation or MTP3 baseline")
            print("Verified previous 3746780 C32 / 32-slot Orthrus reference")
    if args.compare:
        if args.concurrency is None:
            parser.error("--compare requires --concurrency")
        conc = args.concurrency
        expected = verify_baseline(args.baseline, args.trace, args.model, conc)
        actual = verify_formal(args.compare, conc)
        if actual != expected:
            raise ValueError("Orthrus AgentX client invocation differs from the MTP3 baseline")
        if read_json(args.compare / "trace.json") != read_json(args.trace):
            raise ValueError("Orthrus trace differs from MTP3")
        if reference is not None:
            if actual != reference_command:
                raise ValueError("Orthrus slot ablation client settings differ from previous Orthrus")
            options = dict(slots=32, revision=PREFIX_FIX) if args.slots8_reference else {}
            if args.c886_reference:
                options = dict(slots=32, revision=RESERVE_FIX)
            if args.next_revision:
                options = dict(slots=32, revision=args.next_revision)
            check_slot_ablation(reference, read_json(args.compare / "deployment.json"), **options)
        print(f"Verified matching AgentX C{conc} requests/settings and formal results")
    else:
        for conc in ((args.concurrency,) if args.concurrency is not None else (32, 16)):
            command = verify_baseline(args.baseline, args.trace, args.model, conc)
            if reference is not None and command != reference_command:
                raise ValueError("Previous Orthrus client invocation differs from the MTP3 baseline")
            print(f"Verified reusable PR28 MTP3 formal baseline C{conc}")


if __name__ == "__main__":
    main()
