"""Read-only inventory and deterministic C64 sampling from the pinned raw files."""
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import prepare


W = Path("/workspace/models/wangzili/orthrus-eval-work")
R = W / "results/eval-step200-v3-20261228"
A = W / "tp4-deepspec/aiperf"
O = "8e516b695541a6b925a75abc7d75998eda8b4824"
M = "27b5d34e7ba4cc5dcc472c8e8fd0e436c82d43bf"
TRACE = "8fecd2fc56694469f758f0afbbb6335ad3043740"
HUB = A / "hub/datasets--semianalysisai--cc-traces-weka-062126-256k"
LONG = ("throughput_32k", "throughput_100k", "longswe-32k", "longswe-64k", "longswe-128k")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def agentx():
    from aiperf.dataset.loader.weka_trace import WekaTrace, _trace_peak_context_length
    receipt = read(A / "trace-weka-256k.json")
    check(receipt["revision"] == TRACE and receipt["rows"] == 393, "trace receipt")
    trace = HUB / "snapshots" / TRACE / "traces.jsonl"
    h = hashlib.sha256()
    roots, eligible = set(), 0
    with trace.open("rb") as f:
        for row in f:
            h.update(row)
            t = WekaTrace.model_validate_json(row)
            check(t.id not in roots, "duplicate trace")
            roots.add(t.id)
            eligible += bool(t.requests and _trace_peak_context_length(t) <= 262144)
    check(h.hexdigest() == "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef"
          and len(roots) == 393, "trace integrity")
    print("AgentX 256K 根轨迹", eligible, "/393", "C64 可用" if eligible >= 64 else "不足")
    check(eligible >= 64, "AgentX capacity")


def sources():
    return Path(__file__).with_name("long-sources.tsv").read_text()


def raw_sources(root, suite):
    if suite == "deepspec":
        for name, (size, digest) in prepare.DATASETS.items():
            rows = prepare.read_source(root, name, digest)
            check(len(rows) >= size, name)
            if len(rows) > size:
                random.Random(prepare.SEED).shuffle(rows)
            yield name, rows[:size]
        return
    import long_fixture as lf
    buckets = defaultdict(list)
    for line in sources().splitlines():
        repo, rev, name, size, digest = line.split("\t")
        speed = repo == "nvidia/SPEED-Bench"
        if speed != (suite == "speed") or speed and not name.startswith(LONG[:2]):
            continue
        path = root / "long" / repo / rev / name
        check(path.stat().st_size == int(size) and prepare.digest(path.read_bytes()) == digest, name)
        for bucket, ident, prompt in (lf.speed_rows if speed else lf.swe_rows)(path):
            if bucket.startswith(LONG) and prompt:
                buckets[bucket].append((ident, prompt))
    for bucket, rows in sorted(buckets.items()):
        rows.sort()
        random.Random(prepare.SEED).shuffle(rows)
        yield bucket, rows


def scan(root, dest=None, only=None):
    from transformers import AutoTokenizer
    model = W.parent / "Qwen3.8-27B"
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    plan = read(R / "night/matrix.json")
    for suite, context, cap in (("deepspec", 4096, 2048), ("speed", 262144, 2048), ("longswe", 262144, 4096)):
        if only and suite != only:
            continue
        names = {x["dataset"] for x in plan["static"] if x["suite"] == suite}
        result = {}
        counts = []
        for name, source in raw_sources(root, suite):
            if name not in names:
                continue
            seen, rows, count = set(), [], 0
            for ident, prompt in source:
                if ident in seen:
                    continue
                seen.add(ident)
                chat = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = tokenizer(chat, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
                if ids and len(ids) + cap <= context:
                    count += 1
                    if len(rows) < 128:
                        rows.append(dict(id=f"{name}:{ident}", tokens=ids))
            result[name] = rows[:128]
            counts.append(f"{name}={count}" + ("(跳过)" if name == "aime25" else
                          "(待确认)" if count < 96 and suite != "deepspec" else ""))
        print(suite, " ".join(counts), flush=True)
        check(set(result) == names, "missing buckets: " + str(names - set(result)))
        if dest:
            prepare.write_json(dest / (suite + ".json"), result)


def inventory():
    import subprocess
    import re
    info = subprocess.check_output(["npu-smi", "info"], text=True)
    print("空闲 NPU", len(set(re.findall(r"No running processes found in NPU ([0-7])\b", info))), "/8")
    print("可用磁盘 GiB", __import__("shutil").disk_usage(W).free // 2**30)
    if __import__("socket").gethostname().split(".")[0] == "node8":
        base = W / "article50-node8-RJyVM3" / f"tools-clean-v2-{O}-step200"
        run = base / "replay-v2-20261228-111310"
        i = read(run / "identity.json")
        check((i["orthrus"], i["mtp3"], i["step"]) == (O, M, 200), "identity")
        f = run / "frozen-article-requests.jsonl"
        check(prepare.digest(f.read_bytes()) == read(run / "anchor.json")["frozen_sha256"], "anchor")
        print("摘要冻结请求", len(f.read_bytes().splitlines()), "权重", i["step"])
        return
    m = read(R / "manifest.json")
    check((m["orthrus"], m["mtp3"], m["head"]["training_step"]) == (O, M, 200), "identity")
    print("AgentX 客户端", (Path((A / "client-pr28").read_text().strip()) / "bin/aiperf").is_file())
    print("冻结长度文件", len(list((R / "night/lengths").glob("*.json"))))
    for root in (W / "data", W / "data-c64"):
        missing = [name for name in prepare.DATASETS if not prepare.source_path(root, name).is_file()]
        for line in sources().splitlines():
            repo, rev, name, *_ = line.split("\t")
            if (name.startswith(LONG[:2]) or name.endswith(".zip")) and not (root / "long" / repo / rev / name).is_file():
                missing.append(name.split("/")[0])
        print(root.name, "缺", ",".join(missing) or "无")


if __name__ == "__main__":
    if sys.argv[1] == "inventory":
        inventory()
    elif sys.argv[1] == "agentx":
        agentx()
    elif sys.argv[1] == "scan":
        scan(Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) >= 4 else None,
             sys.argv[4] if len(sys.argv) == 5 else None)
    else:
        raise SystemExit(2)
