"""Run one TP4 server at a time, measuring the same closed-loop SSE workload."""

import argparse
import asyncio
import csv
import json
import os
import re
import socket
import statistics
from pathlib import Path
from time import monotonic, perf_counter_ns

import httpx

from prepare import CONTEXT, DATASETS, OUTPUT, REVISION, digest, write_json

ARMS = ("mtp3", "orthrus")
METRICS = {
    "rounds": "vllm:spec_decode_num_drafts",
    "proposed": "vllm:spec_decode_num_draft_tokens",
    "accepted": "vllm:spec_decode_num_accepted_tokens",
}


async def ready(client, pid, timeout, model):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if pid is not None:
            try:
                os.kill(pid, 0)
            except ProcessLookupError as error:
                raise RuntimeError(f"Server process {pid} exited during startup. Check its server log.") from error
        try:
            health = await client.get("/health", timeout=4)
            if health.is_success:
                reply = await client.get("/v1/models", timeout=4)
                reply.raise_for_status()
                card = next((x for x in reply.json()["data"] if x["id"] == model), None)
                if not card or card.get("max_model_len") not in (None, CONTEXT):
                    raise ValueError("Unexpected model or context returned by /v1/models")
                return card
        except httpx.TransportError:
            pass
        await asyncio.sleep(2)
    raise TimeoutError(f"Server did not become ready within {timeout} seconds")


async def counters(client, arm):
    response = await client.get("/metrics")
    response.raise_for_status()
    if arm == "orthrus":
        metrics = response.json()["tp4"]["speculative"]
        if (metrics["method"], metrics["block_size"], metrics["candidates"], metrics["verify_mode"]) != (
                "orthrus", 16, 15, "direct"):
            raise ValueError("Expected Orthrus K16 with direct commit")
        keys = ["rounds", "proposed", "accepted", "capacity_fallbacks", "nonfinite_fallbacks",
                "packed_dispatches", "dual_dispatches", "eight_draft_dispatches",
                "eight_target_dispatches", "eight_ineligible_fallbacks", "four_draft_dispatches",
                "four_target_dispatches", "prepare_ns", "draft_ns", "verify_ns"]
        return {key: int(metrics[key]) for key in keys if key in metrics}
    counts = {}
    for key, name in METRICS.items():
        pattern = rf"^{re.escape(name)}(?:_total)?(?:\{{[^\n]*\}})?\s+(\S+)"
        values = re.findall(pattern, response.text, re.MULTILINE)
        if not values:
            raise ValueError(f"Missing MTP3 counter {name}")
        counts[key] = sum(int(float(value)) for value in values)
    return counts


async def completion(client, args, row, max_tokens, eos):
    tokens = row["tokens"]
    fixed_length = "fixed_output_tokens" in row
    if fixed_length:
        max_tokens = min(max_tokens, row["fixed_output_tokens"])
    payload = dict(model=args.model_name, prompt=tokens, max_tokens=max_tokens,
                   temperature=0, top_p=1, ignore_eos=fixed_length, stream=True,
                   stream_options={"include_usage": True})
    if args.arm == "mtp3":
        payload.update(return_token_ids=True, top_k=-1, repetition_penalty=1.0)
        if not fixed_length:
            payload["stop_token_ids"] = eos
    ids, pieces = [], []
    first = last = done = reason = usage = None
    started = perf_counter_ns()
    async with client.stream("POST", "/v1/completions", json=payload) as response:
        if not response.is_success:
            raise RuntimeError(f"{row['id']}: HTTP {response.status_code}: {(await response.aread())[:700]!r}")
        if not response.headers.get("content-type", "").startswith("text/event-stream"):
            raise ValueError(f"{row['id']}: expected SSE")
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            received = perf_counter_ns()
            data = line[5:].strip()
            if data == "[DONE]":
                done = received
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(f"{row['id']}: {event['error']}")
            if event.get("usage") is not None:
                usage = event["usage"]
            for choice in event.get("choices", []):
                echoed = choice.get("prompt_token_ids")
                if echoed is not None and echoed != tokens:
                    raise ValueError(f"{row['id']}: server changed input IDs")
                chunk = choice.get("token_ids") or []
                piece = choice.get("text") or ""
                ids.extend(chunk)
                pieces.append(piece)
                if chunk or piece:
                    first = first or received
                    last = received
                reason = choice.get("finish_reason") or reason
    if done is None or usage is None or usage.get("prompt_tokens") != len(tokens):
        raise ValueError(f"{row['id']}: incomplete SSE or changed prompt length")
    count = usage["completion_tokens"]
    if reason not in ("stop", "length") or not 0 < count <= max_tokens or (reason == "length" and count != max_tokens):
        raise ValueError(f"{row['id']}: invalid finish state {reason} / {count}")
    if fixed_length and count != max_tokens:
        raise ValueError(f"{row['id']}: expected exactly {max_tokens} output tokens, got {count}")
    # A server may omit a hidden stop token from token IDs but still count it in usage.
    if first is None or len(ids) > count or (args.arm == "orthrus" and len(ids) != count):
        raise ValueError(f"{row['id']}: invalid token stream and usage {len(ids)} / {count}")
    normalized = ids[:-1] if not fixed_length and ids and ids[-1] in eos else ids
    return dict(id=row["id"], completion_tokens=count, prompt_tokens=len(tokens), finish=reason,
                ttft_ms=(first - started) / 1e6,
                tpot_ms=(last - first) / (count - 1) / 1e6 if count > 1 else None,
                e2e_ms=(done - started) / 1e6, text_sha256=digest("".join(pieces).encode()),
                output_ids_sha256=digest(json.dumps(normalized).encode()) if ids else None,
                streamed_ids=len(ids), ids_without_stop=len(normalized))


async def cohort(client, args, rows, concurrency, max_tokens, eos, progress):
    pending = iter(enumerate(rows))
    records = [None] * len(rows)
    finished = 0

    async def worker():
        nonlocal finished
        for index, row in pending:
            records[index] = await completion(client, args, row, max_tokens, eos)
            finished += 1
            if progress and (finished == len(rows) or finished % 25 == 0):
                print(f"  {finished}/{len(rows)} requests", flush=True)

    start = perf_counter_ns()
    workers = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(rows)))]
    try:
        await asyncio.gather(*workers)
    finally:
        for task in workers:
            if not task.done():
                task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
    return records, (perf_counter_ns() - start) / 1e9


def percentile(values, fraction):
    if not values:
        return None
    index = fraction * (len(values) - 1)
    low = int(index)
    high = min(len(values) - 1, low + 1)
    return values[low] + (values[high] - values[low]) * (index - low)


def summarize(records, wall_s, stats):
    out = sum(row["completion_tokens"] for row in records)
    rounds, proposed = stats.get("rounds", 0), stats.get("proposed", 0)
    result = dict(requests=len(records), output_tokens=out, wall_s=wall_s, tok_s=out / wall_s,
                  cap_hits=sum(row["finish"] == "length" for row in records), **stats,
                  draft_accepted_per_round=stats["accepted"] / rounds if rounds else None,
                  acceptance_length=1 + stats["accepted"] / rounds if rounds else None,
                  acceptance_rate=stats["accepted"] / proposed if proposed else None)
    for metric in ("completion_tokens", "ttft_ms", "tpot_ms", "e2e_ms"):
        values = sorted(row[metric] for row in records if row[metric] is not None)
        result[f"{metric}_mean"] = statistics.mean(values) if values else None
        for fraction in (.5, .95):
            result[f"{metric}_p{int(fraction * 100)}"] = percentile(values, fraction)
    return result


def matched_rows(reference, rows, dataset, fixture_hash, model_files, cards):
    raw = (reference / "ar" / dataset / "c1.json").read_bytes()
    baseline = json.loads(raw)
    expected = dict(arm="ar", dataset=dataset, concurrency=1, smoke=False, fixture_sha256=fixture_hash,
                    model_files=model_files, cards=cards, max_tokens=OUTPUT, temperature=0, top_p=1,
                    output_policy="natural")
    if any(baseline["provenance"].get(key) != value for key, value in expected.items()):
        raise ValueError(f"{dataset}: reference is not the matching serial AR run")
    records = baseline["requests"]
    if [row["id"] for row in rows] != [item["id"] for item in records]:
        raise ValueError(f"{dataset}: reference request IDs or order differs")
    matched = []
    for row, record in zip(rows, records, strict=True):
        length = record["completion_tokens"]
        if record["prompt_tokens"] != len(row["tokens"]) or type(length) is not int or not 1 <= length <= OUTPUT:
            raise ValueError(f"{row['id']}: invalid AR reference token counts")
        matched.append(dict(row, fixed_output_tokens=length))
    return matched, digest(raw)


async def run(args):
    data = args.fixture.read_bytes()
    fixture = json.loads(data)
    if (fixture["revision"], fixture["context"], fixture["max_tokens"]) != (REVISION, CONTEXT, OUTPUT):
        raise ValueError("Expected the pinned DeepSpec fixture")
    max_tokens = 32 if args.smoke else fixture["max_tokens"]
    header = dict(fixture_sha256=digest(data), smoke=args.smoke, max_tokens=max_tokens,
                  context=CONTEXT, temperature=0, top_p=1, cards=args.cards,
                  output_policy="fixed_ar_length" if args.length_reference else "natural",
                  model_files=fixture["model_files"], host=os.getenv("BENCH_HOST") or socket.gethostname())
    async with httpx.AsyncClient(base_url=args.url, trust_env=False, timeout=httpx.Timeout(240),
                                 limits=httpx.Limits(max_connections=8, max_keepalive_connections=8)) as client:
        model = await ready(client, args.server_pid, args.ready_timeout, args.model_name)
        health = None
        if args.arm in ("ar", "orthrus"):
            response = await client.get("/health")
            response.raise_for_status()
            health = response.json()
            cfg = health["config"]
            runtime_devices = args.orthrus_runtime_devices or args.cards
            expected = dict(tp=4, dp=1, ep=1, devices=list(map(int, runtime_devices.split(","))),
                            max_model_len=CONTEXT, max_output_tokens=OUTPUT, max_num_seqs=8,
                            max_num_batched_tokens=2048, kv_page_tokens=128, prefix_cache=False,
                            speculative_method="orthrus" if args.arm == "orthrus" else "none", mtp_draft_count=0)
            if any(cfg.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Unexpected effective PyPTO config: {cfg}")
        for dataset in (("gsm8k", "livecodebench") if args.smoke else DATASETS):
            reference_hash = None
            dataset_rows = fixture["rows"][dataset]
            if args.length_reference:
                dataset_rows, reference_hash = matched_rows(
                    args.length_reference, dataset_rows, dataset, header["fixture_sha256"], fixture["model_files"], args.cards
                )
            for concurrency in args.concurrency:
                rows = dataset_rows[:concurrency] if args.smoke else dataset_rows
                path = args.output / args.arm / dataset / f"c{concurrency}.json"
                provenance = dict(arm=args.arm, dataset=dataset, concurrency=concurrency,
                                  launch=args.launch_identity, length_reference_sha256=reference_hash, **header)
                if path.exists():
                    if json.loads(path.read_bytes())["provenance"] != provenance:
                        raise ValueError(f"Saved configuration conflicts with {path}")
                    print(f"Resume: {path}", flush=True)
                    continue
                print(f"{args.arm} {dataset} c{concurrency} ({len(rows)} requests)", flush=True)
                await cohort(client, args, rows[:max(2, concurrency)], concurrency,
                             min(64, max_tokens), fixture["eos"], progress=False)
                before = await counters(client, args.arm) if args.arm != "ar" else {}
                records, wall_s = await cohort(client, args, rows, concurrency, max_tokens,
                                               fixture["eos"], progress=True)
                after = await counters(client, args.arm) if args.arm != "ar" else {}
                stats = {key: after[key] - value for key, value in before.items()}
                if args.arm != "ar" and (min(stats.values()) < 0 or not (0 < stats["rounds"] <= stats["proposed"])
                        or not (0 <= stats["accepted"] <= stats["proposed"])):
                    raise ValueError(f"{args.arm}: invalid or inactive speculation counters {stats}")
                summary = summarize(records, wall_s, stats)
                write_json(path, dict(provenance=provenance, model=model, health=health,
                                      summary=summary, requests=records))
                accepted = summary["draft_accepted_per_round"]
                detail = f", {accepted:.2f} accepted/round" if accepted is not None else ""
                print(f"  {summary['tok_s']:.2f} tok/s{detail}", flush=True)


def report(output, concurrency, smoke):
    table = []
    for dataset in (("gsm8k", "livecodebench") if smoke else DATASETS):
        for active in concurrency:
            base, orthrus = (json.loads((output / arm / dataset / f"c{active}.json").read_bytes())
                             for arm in ARMS)
            common = ("fixture_sha256", "dataset", "concurrency", "smoke", "context",
                      "max_tokens", "temperature", "top_p", "cards", "model_files", "host",
                      "output_policy", "length_reference_sha256")
            if any(base["provenance"][k] != orthrus["provenance"][k] for k in common):
                raise ValueError(f"Unmatched settings for {dataset} c{active}")
            left, right = base["requests"], orthrus["requests"]
            if [x["id"] for x in left] != [x["id"] for x in right]:
                raise ValueError(f"Unmatched requests for {dataset} c{active}")
            row = dict(dataset=dataset, concurrency=active, requests=len(left))
            for prefix, result in zip(ARMS, (base, orthrus)):
                row.update({f"{prefix}_{key}": value for key, value in result["summary"].items()})
            row.update(orthrus_vs_mtp3_pct=(row["orthrus_tok_s"] / row["mtp3_tok_s"] - 1) * 100,
                       output_length_differences=sum(a["completion_tokens"] != b["completion_tokens"]
                                                     for a, b in zip(left, right)),
                       finish_reason_differences=sum(a["finish"] != b["finish"] for a, b in zip(left, right)),
                       text_differences=sum(a["text_sha256"] != b["text_sha256"] for a, b in zip(left, right)),
                       token_id_pairs=sum(bool(a["output_ids_sha256"] and b["output_ids_sha256"])
                                          for a, b in zip(left, right)),
                       token_id_differences=sum(bool(a["output_ids_sha256"] and b["output_ids_sha256"]
                                                     and a["output_ids_sha256"] != b["output_ids_sha256"])
                                                for a, b in zip(left, right)))
            ar_path = output / "ar" / dataset / f"c{active}.json"
            if ar_path.is_file():
                ar = json.loads(ar_path.read_bytes())
                if any(ar["provenance"][k] != base["provenance"][k] for k in common):
                    raise ValueError(f"Unmatched AR settings for {dataset} c{active}")
                if [x["id"] for x in ar["requests"]] != [x["id"] for x in left]:
                    raise ValueError(f"Unmatched AR requests for {dataset} c{active}")
                row.update({f"ar_{k}": v for k, v in ar["summary"].items()})
                row["orthrus_vs_ar_pct"] = (row["orthrus_tok_s"] / row["ar_tok_s"] - 1) * 100
            row["ar_display"] = f"{row['ar_tok_s']:.2f}" if "ar_tok_s" in row else "—"
            table.append(row)
    fields = list(dict.fromkeys(key for row in table for key in row))
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    output_policy = "按串行 AR 的逐题输出长度生成，忽略 EOS" if base["provenance"]["output_policy"] == "fixed_ar_length" else "自然 EOS"
    lines = ["# TP4 Qwen3.8-27B SSE", "", output_policy, "",
             "| 数据集 | 并发 | 请求 | AR tok/s | MTP3 tok/s | Orthrus tok/s | Orthrus vs MTP3 | MTP3 接受/轮 | Orthrus 接受/轮 | 输出长度不同 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    lines.extend(
        "| {dataset} | {concurrency} | {requests} | {ar_display} | {mtp3_tok_s:.2f} | {orthrus_tok_s:.2f} | "
        "{orthrus_vs_mtp3_pct:+.2f}% | {mtp3_draft_accepted_per_round:.2f} | "
        "{orthrus_draft_accepted_per_round:.2f} | {output_length_differences} |".format(**row)
        for row in table)
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output / "summary.md", flush=True)


def parse_concurrency(value):
    counts = tuple(map(int, value.split(",")))
    if len(set(counts)) != len(counts) or any(not 1 <= n <= 8 for n in counts):
        raise argparse.ArgumentTypeError("Choose distinct concurrency values in [1, 8]")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(*ARMS, "ar", "report"))
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--length-reference", type=Path, help="Natural DeepSpec result directory with serial AR outputs")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--concurrency", type=parse_concurrency, default=(1, 2, 4, 8))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--url", default="http://127.0.0.1:18761")
    parser.add_argument("--model-name", default="qwen38-tp4")
    parser.add_argument("--cards", default=os.environ.get("NPU_DEVICES", "4,5,6,7"))
    parser.add_argument("--orthrus-runtime-devices", help="Logical device IDs reported by Orthrus inside its container")
    parser.add_argument("--ready-timeout", type=int, default=1800)
    parser.add_argument("--server-pid", type=int)
    parser.add_argument("--launch-identity", default="manual")
    args = parser.parse_args()
    if args.action == "report":
        report(args.output, args.concurrency, args.smoke)
    else:
        if args.fixture is None:
            parser.error("--fixture is required for benchmarking")
        args.arm = args.action
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
