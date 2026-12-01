#!/usr/bin/env python3
"""Replay exact-length greedy streams against an already-running A3 endpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from threading import Barrier
from time import perf_counter
from urllib.request import Request, urlopen


def request(base_url, route, timeout, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    return urlopen(Request(base_url + route, data=data, headers={"Content-Type": "application/json"}), timeout=timeout)


def stream(base_url, timeout, ids, tokens, barrier):
    payload = dict(prompt=ids, max_tokens=tokens, ignore_eos=True, temperature=0,
                   stream=True, return_token_ids=True, stream_options={"include_usage": True})
    observed, arrivals = [], []
    usage = finish = None
    done = False
    if barrier is not None:
        barrier.wait()
    started = perf_counter()
    sample = {"started": started}
    try:
        with request(base_url, "/v1/completions", timeout, payload) as lines:
            for raw in lines:
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                usage = event.get("usage", usage)
                for choice in event.get("choices", []):
                    chunk = choice.get("token_ids", ())
                    observed.extend(chunk)
                    arrivals.extend([perf_counter()] * len(chunk))
                    finish = choice.get("finish_reason") or finish
        if not done or finish != "length" or len(observed) != tokens or usage is None:
            raise ValueError("Incomplete greedy token stream")
        if (usage["prompt_tokens"], usage["completion_tokens"]) != (len(ids), tokens):
            raise ValueError("Server reported a different token count")
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        sample["error"] = str(error)
    sample.update(finished=perf_counter(), token_ids=observed,
                  ttft_seconds=arrivals[0] - started if arrivals else None,
                  inter_token_seconds=[b - a for a, b in zip(arrivals, arrivals[1:])])
    return sample


def percentile(values, probability):
    return sorted(values)[ceil(len(values) * probability) - 1] if values else None


def summarize(samples):
    good = [r for r in samples if "error" not in r]
    span = max(r["finished"] for r in samples) - min(r["started"] for r in samples)
    per_request_tpot = [sum(r["inter_token_seconds"]) / len(r["inter_token_seconds"])
                        for r in good if r["inter_token_seconds"]]
    return dict(requests=len(samples), completed=len(good), failed=len(samples) - len(good), wall_seconds=span,
                output_tokens_per_second=sum(len(r["token_ids"]) for r in good) / span,
                ttft_p50_seconds=percentile([r["ttft_seconds"] for r in good], .5),
                ttft_p95_seconds=percentile([r["ttft_seconds"] for r in good], .95),
                tpot_p50_seconds=percentile(per_request_tpot, .5),
                tpot_p95_seconds=percentile(per_request_tpot, .95),
                itl_p95_seconds=percentile([t for r in good for t in r["inter_token_seconds"]], .95))


def server_metrics(base_url, timeout):
    with request(base_url, "/metrics", timeout) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--input-ids", type=Path, required=True)
    parser.add_argument("--contexts", type=int, nargs="+", default=(64, 256, 480))
    parser.add_argument("--concurrencies", type=int, nargs="+", default=(1, 4))
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--per-client", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--against", type=Path, help="Require exact token parity with a matching reference report")
    args = parser.parse_args()
    fixture = args.input_ids.read_bytes()
    tokens = json.loads(fixture)["input_ids"]
    if (min(*args.contexts, *args.concurrencies, args.output_tokens, args.per_client) < 1
            or args.timeout <= 0 or max(args.contexts) + max(args.concurrencies) * args.per_client > len(tokens)):
        parser.error("Use positive settings and enough fixture tokens for every replay offset")
    contract = dict(input_sha256=sha256(fixture).hexdigest(), contexts=list(args.contexts),
                    http_concurrencies=list(args.concurrencies), output_tokens=args.output_tokens,
                    requests_per_client=args.per_client, greedy=True, ignore_eos=True)
    reference = json.loads(args.against.read_text()) if args.against else None
    if reference and (not reference["passed"] or reference["contract"] != contract):
        parser.error("The reference must be successful and use the same replay contract")
    base_url = args.url.rstrip("/")
    initial_metrics = server_metrics(base_url, args.timeout)
    results = {}
    for context in args.contexts:
        for concurrency in args.concurrencies:
            key = f"{context}/{concurrency}"
            count = concurrency * args.per_client
            warmup = stream(base_url, args.timeout, tokens[:context], args.output_tokens, None)
            if "error" in warmup:
                results[key] = {"passed": False, "warmup": warmup}
                continue
            before = server_metrics(base_url, args.timeout)
            barrier = Barrier(concurrency)

            def replay(index):
                offset = index + 1
                return stream(base_url, args.timeout, tokens[offset:offset + context], args.output_tokens,
                              barrier if index < concurrency else None)

            with ThreadPoolExecutor(concurrency) as pool:
                samples = list(pool.map(replay, range(count)))
            after = server_metrics(base_url, args.timeout)
            before_counts = before.get("frozen_batch_counts", {})
            batch_counts = {phase: {size: value - before_counts.get(phase, {}).get(size, 0)
                                    for size, value in counts.items()}
                            for phase, counts in after.get("frozen_batch_counts", {}).items()}
            parity = None if reference is None else (
                [s["token_ids"] for s in samples] == [s["token_ids"] for s in reference["cases"][key]["samples"]]
            )
            metrics = summarize(samples)
            results[key] = dict(passed=not metrics["failed"] and parity is not False, exact_tokens=parity,
                                warmup=warmup, metrics=metrics, samples=samples, frozen_batch_counts=batch_counts)
            if reference is not None and results[key]["passed"]:
                baseline = reference["cases"][key]["metrics"]
                speedup = metrics["output_tokens_per_second"] / baseline["output_tokens_per_second"]
                results[key]["throughput_comparison"] = dict(
                    baseline_tok_s=baseline["output_tokens_per_second"], speedup=speedup,
                    gain_pct=(speedup - 1) * 100, meets_ten_percent=speedup >= 1.10,
                )
    final_metrics = server_metrics(base_url, args.timeout)
    report = dict(passed=all(row["passed"] for row in results.values()), contract=contract, cases=results,
                  server_before=initial_metrics, server_after=final_metrics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: row.get("metrics", row["passed"]) for key, row in results.items()}))
    raise SystemExit(not report["passed"])


if __name__ == "__main__":
    main()
