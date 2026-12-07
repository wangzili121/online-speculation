"""Run a clean loopback SSE benchmark on the resident TP2 width variants."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import socket
from statistics import quantiles, median
from threading import Thread
from time import monotonic_ns, sleep
from urllib.request import Request, urlopen

import uvicorn

from serving import api
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine

from width_sources import DraftArms, WIDTHS, local_prompts


def request_json(base, path):
    with urlopen(base + path, timeout=30) as response:
        return json.load(response)


def stream(base, prompt, output_limit):
    """Measure request submission, token-bearing SSE events and stream completion."""
    payload = dict(prompt=prompt, stream=True, temperature=0, max_tokens=output_limit,
                   ignore_eos=True, stream_options={"include_usage": True})
    request = Request(base + "/v1/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    times = []
    tokens = []
    usage = finish = None
    done = False
    start = monotonic_ns()
    with urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            event = line[6:].strip()
            if event == b"[DONE]":
                done = True
                break
            packet = json.loads(event)
            if "error" in packet:
                raise RuntimeError(packet["error"])
            usage = packet.get("usage", usage)
            for choice in packet.get("choices", ()):
                finish = choice.get("finish_reason") or finish
                emitted = choice.get("token_ids") or []
                if emitted:
                    times.append((monotonic_ns() - start, len(emitted)))
                    tokens.extend(emitted)
    elapsed = monotonic_ns() - start
    if not (done and usage and times and finish == "length"
            and usage["completion_tokens"] == len(tokens) == output_limit
            and usage["prompt_tokens"] == len(prompt)):
        raise RuntimeError((done, finish, usage, len(tokens)))
    return {"tokens": tokens, "usage": usage, "elapsed_ns": elapsed, "stream_chunks": times,
            "ttft_ms": times[0][0] / 1e6,
            "tpot_ms": (times[-1][0] - times[0][0]) / (len(tokens) - 1) / 1e6}


def summary(rows):
    stats = Counter()
    for row in rows:
        stats.update(row["stats"])
    rounds = stats["rounds"]
    def p95(key):
        return quantiles([row[key] for row in rows], n=100, method="inclusive")[94]
    tokens = sum(len(row["tokens"]) for row in rows)
    return {
        "requests": len(rows), "tokens": tokens,
        "total_prompt_tokens": sum(row["usage"]["prompt_tokens"] for row in rows),
        "tok_s": tokens * 1e9 / sum(row["elapsed_ns"] for row in rows),
        "ttft_p50_ms": median(row["ttft_ms"] for row in rows), "ttft_p95_ms": p95("ttft_ms"),
        "tpot_p50_ms": median(row["tpot_ms"] for row in rows), "tpot_p95_ms": p95("tpot_ms"),
        "accepted_per_round": stats["accepted"] / rounds,
        "draft_ms_per_round": stats["draft_ns"] / rounds / 1e6,
        "verify_ms_per_round": stats["verify_ns"] / rounds / 1e6,
        "verify_calls_per_round": stats["verify_calls"] / rounds,
    }


def main():
    config = ServingConfig.from_env()
    if not (config.max_num_seqs == 1 and config.max_model_len == 2048 and config.draft_width == 32
            and config.orthrus_verify_rows == 16 and not config.prefix_cache and not config.async_scheduling
            and not config.orthrus_online_layers and not os.getenv("SA_PROFILE_OUTPUT")):
        raise ValueError("Expected the fixed-head TP2/C1/K32 benchmark envelope")
    engine = InferenceEngine(config)
    arms = DraftArms(config, engine)
    if os.getenv("BENCH_COMPILE_ONLY") == "1":
        print(f"Compiled {len(arms.compile())} serving programs", flush=True)
        return

    api.InferenceEngine = lambda _: engine
    native_prompts = local_prompts(engine, Path(os.environ["BENCH_DATA"]), 4)
    sources = [native_prompts[name][i] for i in range(4) for name in native_prompts]
    prefix = [token for prompt in sources for token in prompt] * 3
    cases = [(f"isl{length}", index, prefix[index:index + length - len(prompt[-length:])] + prompt[-length:])
             for length in (128, 256, 512, 1024) for index, prompt in enumerate(sources[:4])]
    cases += [("long", index, prefix[index:index + length - len(sources[index])] + sources[index])
              for index, length in enumerate((1100, 1400, 1650, 1919))]
    assert all(len(prompt) == (int(group[3:]) if group.startswith("isl") else (1100, 1400, 1650, 1919)[i])
               for group, i, prompt in cases)
    pick = random.Random(20110001)
    result = {"complete": False, "client": "loopback-urllib-sse-v1", "topology": "unified-TP2-A2",
              "benchmark_stage": "blueprint fixed-length C1 diagnostic",
              "source": os.environ["BENCH_SOURCE"], "cards": os.environ["BENCH_PHYSICAL_CARDS"],
              "context": 2048, "budget": config.max_num_batched_tokens, "concurrency": 1,
              "async_scheduling": False, "prefix_cache": False, "sampling": "greedy, ignore_eos",
              "max_output": 64, "warmup": 2, "repeats": 1,
              "verifier": {"8": 8, "16": "adaptive 8/16", "32": "adaptive 8/16"},
              "model_index_sha256": sha256((config.model_root / "model.safetensors.index.json").read_bytes()).hexdigest(),
              "head_manifest_sha256": sha256((config.orthrus_head / "manifest.json").read_bytes()).hexdigest(),
              "workload_sha256": sha256(json.dumps(cases, separators=(",", ":")).encode()).hexdigest(),
              "failures": [], "mismatches": [], "rows": []}
    path = Path(os.environ["BENCH_OUTPUT"]) / "report.json"
    def save():
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, separators=(",", ":")))
        temporary.replace(path)

    def settle():
        deadline = monotonic_ns() + 15_000_000_000
        while monotonic_ns() < deadline:
            state = request_json(base, "/metrics")
            if not engine.runner.requests and state["scheduler"]["active"] == state["scheduler"]["queued"] == 0:
                return state["model_execution"]["speculative"]
            sleep(.01)
        raise RuntimeError("Request did not retire")

    server = uvicorn.Server(uvicorn.Config(api.app, log_level="warning", access_log=False))
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    base = f"http://127.0.0.1:{sock.getsockname()[1]}"
    thread = Thread(target=server.run, kwargs={"sockets": [sock]})
    save()
    Path(os.environ["ORTHRUS_DEVICE_ADMISSION"]).touch()
    thread.start()
    try:
        limit = monotonic_ns() + 1200_000_000_000
        while not server.started and thread.is_alive() and monotonic_ns() < limit:
            sleep(.1)
        assert server.started, "Server startup failed"
        request_json(base, "/health")
        for width in WIDTHS:
            for reuse in (False, True):
                settle()
                arms.select(width, reuse)
                for _, _, prompt in (cases[0], cases[-1]):
                    stream(base, prompt, 16)
                    settle()
        print("SSE arms warmed", flush=True)
        for group, index, prompt in cases:
            options = [(width, reuse) for width in WIDTHS for reuse in ((False, True) if group == "long" else (False,))]
            pick.shuffle(options)
            this_case = []
            for width, reuse in options:
                before = settle()
                arms.select(width, reuse)
                try:
                    row = stream(base, prompt, 64)
                except Exception as exc:
                    result["failures"].append({"group": group, "index": index, "width": width, "reuse": reuse,
                                               "error": str(exc)})
                    save()
                    raise
                after = settle()
                row.update(group=group, index=index, width=width, reuse=reuse,
                           stats={key: after[key] - before[key] for key in
                                  ("rounds", "accepted", "proposed", "verify_calls", "draft_ns", "verify_ns",
                                   "restore_ns", "rejected_rounds")})
                this_case.append(row)
                result["rows"].append(row)
            if any(row["tokens"] != this_case[0]["tokens"] for row in this_case[1:]):
                result["mismatches"].append({"group": group, "index": index, "kind": "width_output"})
            for width in WIDTHS if group == "long" else ():
                ref, opt = sorted((r for r in this_case if r["width"] == width), key=lambda r: r["reuse"])
                if ref["tokens"] != opt["tokens"] or any(ref["stats"][k] != opt["stats"][k]
                      for k in ("rounds", "accepted", "proposed", "verify_calls", "rejected_rounds")):
                    result["mismatches"].append({"group": group, "index": index, "width": width, "kind": "optimization"})
            save()
            print(f"Measured {group} request {index}", flush=True)
        result["summary"] = {}
        for group in ("isl128", "isl256", "isl512", "isl1024", "long"):
            result["summary"][group] = {
                f"k{width}-{'reuse' if reuse else 'reference'}": summary(
                    [row for row in result["rows"] if row["group"] == group and row["width"] == width
                     and row["reuse"] == reuse])
                for width in WIDTHS for reuse in ((False, True) if group == "long" else (False,))
            }
        result["complete"] = True
        save()
    finally:
        server.should_exit = True
        thread.join(timeout=30)


if __name__ == "__main__":
    main()
