"""Reuse only valid AgentX MTP3 cells with identical public trace and launch settings."""
import argparse
import json
from pathlib import Path
import shutil
import socket
import sys

from blueprint import AGENTX_DATASET, AGENTX_DURATION, CHAT, TOKENIZER
from prepare import digest


def load(path):
    return json.loads(path.read_bytes())


def reuse(source, dest, model, trace, cards, launch, counts):
    expected = dict(arm="mtp3", host=socket.gethostname(), physical_cards=list(map(int, cards.split(","))),
                    tp=4, dp=1, pd_mode="pd-hybrid", model_index_sha256=digest((model/"model.safetensors.index.json").read_bytes()),
                    tokenizer_sha256=digest((model/"tokenizer.json").read_bytes()), software=launch,
                    model_context=262144, max_active=8, prefix_cache=True, step_budget=4096,
                    pypto_kv_admission_tokens=None)
    old = source / "mtp3"
    try:
        if load(old/"deployment.json") != expected or load(old/"trace.json") != load(trace):
            raise ValueError("deployment or trace differs")
        if (source/"cpuset.txt").read_bytes() != (dest/"cpuset.txt").read_bytes():
            raise ValueError("CPU affinity differs")
    except (OSError, ValueError) as exc:
        print(f"AgentX baseline not reusable: {exc}", file=sys.stderr)
        return "fill"
    target = dest/"mtp3"
    copied = 0
    for c in counts.split(","):
        cell = old/f"c{c}"
        try:
            command = load(cell/"command.json")
            expected_options = {"--scenario":"inferencex-agentx-mvp", "--public-dataset":AGENTX_DATASET,
                                "--tokenizer":TOKENIZER, "--endpoint-type":"chat", "--concurrency":c,
                                "--max-context-length":"262144", "--random-seed":"20260707",
                                "--cache-bust":"first_turn_prefix", "--benchmark-duration":str(AGENTX_DURATION),
                                "--model":"qwen38-tp4"}
            if any(command[command.index(k)+1] != v for k,v in expected_options.items()):
                continue
            if json.loads(command[command.index("--extra-inputs")+1]) != CHAT or "--streaming" not in command:
                continue
            validation = load(cell/"validation.json")
            profile = load(cell/"aiperf/profile_export_aiperf.json")
            if not validation.get("valid") or not profile["output_token_throughput"]["avg"] > 0:
                continue
            files = ("validation.json", "command.json", "metrics-before.txt", "metrics-after.txt",
                     "aiperf/profile_export_aiperf.json")
            if not all((cell/f).is_file() for f in files):
                continue
            if (cell/"aiperf/profile_export.jsonl").is_file():
                files += ("aiperf/profile_export.jsonl",)
            dst = target/f"c{c}"
            if dst.exists():
                if not (dst/"validation.json").is_file() or not load(dst/"validation.json").get("valid"):
                    continue
                if any((dst/f).read_bytes() != (cell/f).read_bytes() for f in files):
                    # A completed cell measured by this retake is also a valid baseline.
                    continue
            else:
                for f in files:
                    path = dst/f
                    path.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(cell/f,path)
            copied += 1
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue
    if copied:
        for f in ("deployment.json", "trace.json"):
            path = target/f
            if path.exists() and load(path) != load(old/f):
                raise ValueError(f"Existing AgentX baseline conflicts: {path}")
            shutil.copyfile(old/f,path)
    print(f"AgentX reused {copied} historical MTP3 cells from {source}", file=sys.stderr)
    return "reuse" if copied == len(counts.split(",")) else "fill"


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for key in ("source","dest","model","trace"):
        p.add_argument(key,type=Path)
    for key in ("cards","launch","counts"):
        p.add_argument(key)
    a=p.parse_args()
    print(reuse(a.source,a.dest,a.model,a.trace,a.cards,a.launch,a.counts))
