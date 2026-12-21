"""Check the formal PR28 AgentX baseline before reusing it for an Orthrus-only campaign."""
import argparse
import hashlib
import json
from pathlib import Path
import socket

from blueprint import AGENTX_DATASET, CHAT, TOKENIZER, read_json
import native_mtp

PR28 = "27b5d34e7ba4cc5dcc472c8e8fd0e436c82d43bf"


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--concurrency", type=int, choices=(32, 16))
    args = parser.parse_args()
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
        print(f"Verified matching AgentX C{conc} requests/settings and formal results")
    else:
        for conc in ((args.concurrency,) if args.concurrency is not None else (32, 16)):
            verify_baseline(args.baseline, args.trace, args.model, conc)
            print(f"Verified reusable PR28 MTP3 formal baseline C{conc}")


if __name__ == "__main__":
    main()
