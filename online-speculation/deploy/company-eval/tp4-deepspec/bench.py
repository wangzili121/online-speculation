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

from eval_runtime import HEADER
import core_profile
import native_mtp
import reuse_orthrus
import retake_baseline
import ultimate_match
import kv_audit
from prepare import CONTEXT, DATASETS, OUTPUT, REVISION, digest, write_json

ARMS = ("mtp3", "orthrus", "orthrus-m64")
METRICS = {
    "rounds": "vllm:spec_decode_num_drafts",
    "proposed": "vllm:spec_decode_num_draft_tokens",
    "accepted": "vllm:spec_decode_num_accepted_tokens",
}


async def ready(client, pid, timeout, model, context=CONTEXT):
    from httpx import TransportError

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
                if not card or card.get("max_model_len") not in (None, context):
                    raise ValueError("Unexpected model or context returned by /v1/models")
                return card
        except TransportError:
            pass
        await asyncio.sleep(2)
    raise TimeoutError(f"Server did not become ready within {timeout} seconds")


async def counters(client, arm, profile=None, evidence=None, *, prefix_hits=False):
    response = await client.get("/metrics")
    response.raise_for_status()
    if arm.startswith("orthrus"):
        snapshot = response.json()["tp4"]
        metrics = snapshot["speculative"]
        if ((metrics["method"], metrics["block_size"]) != ("orthrus", 16)
                or metrics.get("verify_mode", "direct") != "direct"):
            raise ValueError("Expected Orthrus K16 with direct commit")
        width = metrics.get("eight_verify_width")
        if profile:
            if metrics.get("verify_max_candidates", metrics["candidates"]) != profile["cap"]:
                raise ValueError("Orthrus running with unexpected candidate cap")
            if ("dual_view" in metrics) != profile["dual"] or width not in (None, profile["cap"] + 1):
                raise ValueError("Orthrus verifier geometry differs from launch plan")
        elif (arm == "orthrus-m64" and width != 8) or (arm == "orthrus" and width not in (None, 16)):
            raise ValueError(f"{arm}: unexpected eight-lane verifier width {width}")
        keys = ["rounds", "proposed", "accepted", "capacity_fallbacks", "nonfinite_fallbacks",
                "packed_dispatches", "dual_dispatches", "eight_draft_dispatches",
                "eight_target_dispatches", "eight_ineligible_fallbacks", "four_draft_dispatches",
                "four_target_dispatches", "prepare_ns", "draft_ns", "verify_ns",
                "eight_request_rounds", "eight_tail_rounds", "eight_tail_tokens",
                "eight_live_8_rounds"]
        counts = {key: int(metrics[key]) for key in keys if key in metrics}
        if profile and profile.get("dynamic_block"):
            dynamic = metrics.get("dynamic_width", {})
            if dynamic.get("widths") != [4, 8, 16] or metrics.get("entropy_wave_packing") is not True:
                raise ValueError("Dynamic-width runtime was not enabled")
            for width in (4, 8, 16):
                waves = dynamic["executed_waves"][str(width)]
                counts[f"dynamic_k{width}_waves"] = sum(waves.values())
                counts[f"dynamic_k{width}_request_rounds"] = sum(int(n)*v for n,v in waves.items())
        if profile and profile.get("matched_native_both"):
            cache = snapshot["cache"]
            if metrics.get("host_prefix_mirror_active") is not False or any(cache.get(k) != 0 for k in ("host_snapshot_spills", "host_snapshot_restores")):
                raise ValueError("Ultimate benchmark unexpectedly used host prefix mirrors")
            counts.update(host_snapshot_spills=0, host_snapshot_restores=0)
        if os.getenv("CORE_DEEPSPEC_WIDE_RETAKE") == "1":
            if set(metrics.get("wide_short_graphs", [])) != {"L16/K8", "L32/K4"}:
                raise ValueError("Missing wide short closed-loop graph registration")
            executed = metrics["dynamic_width"]["executed_waves"]
            counts.update(
                l16_k8_waves=sum(v for n, v in executed["8"].items() if 8 < int(n) <= 16),
                l32_k4_waves=sum(v for n, v in executed["4"].items() if 16 < int(n) <= 32),
            )
            if evidence is not None:
                hbm = [r.get("sampled_peak_hbm_bytes") for r in snapshot["memory"]]
                if len(hbm) != 4 or any(type(v) is not int or v <= 0 for v in hbm):
                    raise ValueError("Missing four-rank sampled HBM peak")
                evidence["sampled_process_peak_hbm_gib"] = max(hbm) / 2**30
        for phase in ("draft", "verify"):
            if phase + "_ms" in metrics and phase + "_ns" not in counts:
                counts[phase + "_ns"] = round(metrics[phase + "_ms"] * 1e6)
        if profile:
            for name in ("waves", "primes", "drains"):
                counts[f"dual_view_{name}"] = metrics.get("dual_view", {}).get(name, 0)
            for active in range(1, 9):
                key = f"eight_live_{active}_rounds"
                counts[key] = metrics.get(key, 0)
        if prefix_hits:
            counts["prefix_cache_hits_tokens"] = response.json()["tp4"]["cache"]["prefix_cache_hits_tokens"]
        if evidence is not None:
            kv_audit.capture_metrics(arm, response, counts, evidence)
        return counts
    if arm == "mtp3" and native_mtp.enabled():
        counts = native_mtp.counters(response.json())
        if prefix_hits:
            counts["prefix_cache_hits_tokens"] = response.json()["tp4"]["cache"]["prefix_cache_hits_tokens"]
        if evidence is not None:
            kv_audit.capture_metrics(arm, response, counts, evidence)
        return counts
    counts = {}
    for key, name in dict(METRICS, preemptions="vllm:num_preemptions").items():
        pattern = rf"^{re.escape(name)}(?:_total)?(?:\{{[^\n]*\}})?\s+(\S+)"
        values = re.findall(pattern, response.text, re.MULTILINE)
        if not values and key == "preemptions":
            continue
        if not values:
            raise ValueError(f"Missing MTP3 counter {name}")
        counts[key] = sum(int(float(value)) for value in values)
    if evidence is not None:
        kv_audit.capture_metrics(arm, response, counts, evidence)
    return counts


async def completion(client, args, row, max_tokens, eos, namespace=None):
    tokens = row["tokens"]
    fixed_length = "fixed_output_tokens" in row
    if fixed_length:
        max_tokens = min(max_tokens, row["fixed_output_tokens"])
    payload = dict(model=args.model_name, prompt=tokens, max_tokens=max_tokens,
                   temperature=0, top_p=1, ignore_eos=fixed_length, stream=True,
                   stream_options={"include_usage": True})
    if args.arm == "mtp3" and not native_mtp.enabled():
        payload.update(return_token_ids=True, top_k=-1, repetition_penalty=1.0)
        if not fixed_length:
            payload["stop_token_ids"] = eos
    ids, pieces = [], []
    first = last = done = reason = usage = None
    itl_ns = itl_tokens = 0
    started = perf_counter_ns()
    options = {"headers": {HEADER: namespace}} if namespace else {}
    async with client.stream("POST", "/v1/completions", json=payload, **options) as response:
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
                    if last is not None and chunk:
                        itl_ns += received - last
                        itl_tokens += len(chunk)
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
    if first is None or len(ids) > count or (args.arm.startswith("orthrus") and len(ids) != count):
        raise ValueError(f"{row['id']}: invalid token stream and usage {len(ids)} / {count}")
    normalized = ids[:-1] if not fixed_length and ids and ids[-1] in eos else ids
    return dict(id=row["id"], completion_tokens=count, prompt_tokens=len(tokens), finish=reason,
                ttft_ms=(first - started) / 1e6,
                itl_ms=itl_ns / itl_tokens / 1e6 if itl_tokens else None,
                tpot_ms=(last - first) / (count - 1) / 1e6 if count > 1 else None,
                e2e_ms=(done - started) / 1e6, text_sha256=digest("".join(pieces).encode()),
                output_ids_sha256=digest(json.dumps(normalized).encode()) if ids else None,
                streamed_ids=len(ids), ids_without_stop=len(normalized))


async def cohort(client, args, rows, concurrency, max_tokens, eos, progress, namespace=None):
    pending = iter(enumerate(rows))
    records = [None] * len(rows)
    finished = active = peak = 0

    async def worker():
        nonlocal finished, active, peak
        for index, row in pending:
            active += 1
            peak = max(peak, active)
            try:
                records[index] = await completion(client, args, row, max_tokens, eos, namespace)
            finally:
                active -= 1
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
    return records, (perf_counter_ns() - start) / 1e9, peak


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
    for metric in ("completion_tokens", "ttft_ms", "tpot_ms", "itl_ms", "e2e_ms"):
        values = sorted(row[metric] for row in records if row.get(metric) is not None)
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
    for row, record in zip(rows, records):
        length = record["completion_tokens"]
        if record["prompt_tokens"] != len(row["tokens"]) or type(length) is not int or not 1 <= length <= OUTPUT:
            raise ValueError(f"{row['id']}: invalid AR reference token counts")
        matched.append(dict(row, fixed_output_tokens=length))
    return matched, digest(raw)


def result_header(data, fixture, smoke, cards, fixed):
    return dict(fixture_sha256=digest(data), smoke=smoke, max_tokens=32 if smoke else fixture["max_tokens"],
                context=fixture["context"], temperature=0, top_p=1, cards=cards,
                output_policy="fixed_ar_length" if fixed else "natural",
                model_files=fixture["model_files"], host=os.getenv("BENCH_HOST") or socket.gethostname())


async def run(args):
    import httpx

    data = args.fixture.read_bytes()
    fixture = json.loads(data)
    profile = core_profile.profile(args.core, args.concurrency, fixture) if args.core else None
    if not profile and (fixture["revision"], fixture["context"], fixture["max_tokens"]) != (REVISION, CONTEXT, OUTPUT):
        raise ValueError("Expected the pinned DeepSpec fixture")
    audit = profile and profile.get("resource_audit")
    match_both = bool(profile and profile.get("matched_native_both"))
    if match_both and (not native_mtp.enabled() or args.smoke or args.arm not in ("mtp3", "orthrus")):
        raise ValueError("Equal-length native evaluation requires the complete paired benchmark")
    fixed_rows, reference_hashes = {}, {}
    plan = core_profile.capacity_plan(fixture, profile, args.concurrency) if audit else {}
    header = result_header(data, fixture, args.smoke, args.cards, args.length_reference is not None)
    if profile:
        header["core_profile"] = profile
    if os.getenv("CORE_PR27_SMOKE") == "1":
        header["diagnostic_sample_count"] = 8
    max_tokens = header["max_tokens"]
    slots = profile["slots"] if profile else 8
    timeout = 3600 if fixture["context"] > CONTEXT else 240
    m64_dispatches = 0
    effective_plan = args.output / "kv-effective.json"
    limits = httpx.Limits(max_connections=slots + int(bool(audit)), max_keepalive_connections=slots)
    async with httpx.AsyncClient(base_url=args.url, trust_env=False, timeout=httpx.Timeout(timeout),
                                 limits=limits) as client:
        model = await ready(client, args.server_pid, args.ready_timeout, args.model_name, fixture["context"])
        health = None
        if args.arm != "mtp3" or native_mtp.enabled():
            response = await client.get("/health")
            response.raise_for_status()
            health = response.json()
            cfg = health["config"]
            runtime_devices = args.orthrus_runtime_devices or args.cards
            expected = dict(tp=4, dp=1, ep=1, devices=list(map(int, runtime_devices.split(","))),
                            max_model_len=fixture["context"], max_output_tokens=fixture["max_tokens"], max_num_seqs=slots,
                            max_num_batched_tokens=2048, kv_page_tokens=128, prefix_cache=False,
                            speculative_method="none" if args.arm in ("ar", "mtp3") else "orthrus",
                            mtp_draft_count=3 if args.arm == "mtp3" else 0)
            if "speculative_method" not in cfg:
                expected.pop("speculative_method")
            if profile:
                expected.update(max_num_batched_tokens=profile["step"], kv_admission_budget_tokens=profile["kv"])
                if native_mtp.enabled() or profile.get("paired_kv_pool"):
                    expected["kv_pool_tokens"] = profile["kv"]
            if any(cfg.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Unexpected effective PyPTO config: {cfg}")
        if audit and args.arm == "mtp3":
            response = await client.get("/metrics")
            response.raise_for_status()
            if native_mtp.enabled():
                kv = kv_audit.native_mtp_capacity(response.json())
                page, available = 128, min(kv["admission_budget_pages"],kv["pool_pages"]-1) * 128
            else:
                kv = kv_audit.vllm_config(response.text)
                page = kv.get("effective_attention_block_size") or kv.get("block_size")
                available = kv.get("kv_cache_size_tokens")
            if match_both:
                # Preflight both usable pools. The final live Orthrus capacity is
                # measured before its own timed cells and can only reduce this plan.
                graph = json.loads((args.output / "pypto-config.json").read_bytes())["orthrus"]
                watermark = 16 if profile["context"] > CONTEXT else 0
                available = min(profile["kv"], available, (graph["pool_pages"] - 1 - watermark)*128)
                actual_receipt = args.output / "actual-common-kv.json"
                if actual_receipt.is_file():
                    available = min(available, json.loads(actual_receipt.read_bytes())["tokens"])
                selected = os.getenv("CORE_CELLS", "").split(",") if os.getenv("CORE_CELLS") else list(plan)
                for dataset in dict.fromkeys(cell.rsplit("/c", 1)[0] for cell in selected):
                    input_rows = fixture["rows"][dataset]
                    path = ultimate_match.ref_path(args.output, dataset)
                    if not path.exists():
                        candidates = [c for c in args.concurrency if f"{dataset}/c{c}" in plan and
                                      len(input_rows)>=c and core_profile.required_tokens(input_rows,c,max_tokens,128)<=available]
                        if not candidates:
                            continue
                        ref_c = max(candidates)
                        print(f"MTP3 natural length reference {dataset} c{ref_c} ({len(input_rows)} requests)", flush=True)
                        records, _, _ = await cohort(client,args,input_rows,ref_c,max_tokens,fixture["eos"],progress=True)
                        path.parent.mkdir(parents=True,exist_ok=True)
                        ref_prov = dict(header, arm="mtp3",dataset=dataset,concurrency=ref_c,launch=args.launch_identity,output_policy="natural")
                        write_json(path,dict(provenance=ref_prov,requests=records))
                    fixed_rows[dataset],reference_hashes[dataset]=ultimate_match.validate_reference(path,dataset,input_rows,header,args.launch_identity)
                plan = ultimate_match.fixed_plan(fixture,profile,args.concurrency,fixed_rows,available)
            for cell, entry in plan.items():
                if match_both or entry["status"] != "READY" or not (page and available):
                    continue
                dataset, concurrency = cell.rsplit("/c", 1)
                needed = core_profile.required_tokens(fixture["rows"][dataset], int(concurrency),
                                                      profile["output"], page)
                if needed > available:
                    entry.update(status="SKIPPED_KV", reason="PyPTO MTP3 KV capacity" if native_mtp.enabled() else "vLLM KV capacity",
                                 required_tokens=needed, budget=available)
            orth_receipt = args.output / "orth-reuse.json"
            if orth_receipt.is_file():
                source_plan = json.loads(orth_receipt.read_bytes())["plan"]
                for cell, historical in source_plan.items():
                    if historical["status"] != "READY":
                        plan[cell] = historical
            if effective_plan.is_file() and json.loads(effective_plan.read_bytes()) != plan:
                raise ValueError("MTP3 capacity changed during resume. Use a new stage directory.")
            write_json(effective_plan, plan)
        elif audit:
            plan = json.loads(effective_plan.read_bytes())
            if match_both:
                response = await client.get("/metrics")
                response.raise_for_status()
                cache=response.json()["tp4"]["cache"]
                available=min(profile["kv"],cache["admission_budget_pages"]*128,
                              (cache["free_blocks"]+cache["used_blocks"]-cache["admission_watermark_pages"])*128)
                prior_budget = min(entry['budget'] for entry in plan.values())
                available = min(available,prior_budget)
                write_json(args.output/"actual-common-kv.json",dict(tokens=available))
                for dataset in dict.fromkeys(cell.rsplit("/c",1)[0] for cell in plan):
                    path=ultimate_match.ref_path(args.output,dataset)
                    if path.is_file():
                        fixed_rows[dataset],reference_hashes[dataset]=ultimate_match.validate_reference(path,dataset,fixture["rows"][dataset],header)
                plan=ultimate_match.fixed_plan(fixture,profile,args.concurrency,fixed_rows,available)
                write_json(effective_plan,plan)
        names = core_profile.datasets(fixture, profile, args.smoke) if profile else (
            ("gsm8k", "livecodebench") if args.smoke else DATASETS)
        requested = os.getenv("CORE_CELLS", "")
        if audit and requested:
            # The explicit cell plan gives the requested dataset order for both services.
            names = tuple(dict.fromkeys(cell.rsplit("/c", 1)[0] for cell in requested.split(",")))
        for dataset in names:
            reference_hash = None
            dataset_rows = fixture["rows"][dataset]
            if args.replay_383:
                if dataset != "livecodebench":
                    continue
                if dataset_rows[12]["id"] != "livecodebench:383":
                    raise ValueError("Unexpected 383 fixture order")
                dataset_rows = dataset_rows[:13]
                header["diagnostic_prefix"] = 13
            if args.length_reference:
                dataset_rows, reference_hash = matched_rows(
                    args.length_reference, dataset_rows, dataset, header["fixture_sha256"], fixture["model_files"], args.cards
                )
            for concurrency in args.concurrency:
                if audit and f"{dataset}/c{concurrency}" not in plan:
                    continue
                if audit and plan[f"{dataset}/c{concurrency}"]["status"] != "READY":
                    print(f"SKIPPED_KV {dataset} c{concurrency}", flush=True)
                    continue
                rows = dataset_rows[:concurrency] if args.smoke else dataset_rows
                if os.getenv("CORE_PR27_SMOKE") == "1":
                    rows = rows[:8]
                path = args.output / args.arm / dataset / f"c{concurrency}.json"
                provenance = dict(arm=args.arm, dataset=dataset, concurrency=concurrency,
                                  launch=args.launch_identity, length_reference_sha256=reference_hash, **header)
                if match_both:
                    rows=fixed_rows[dataset]
                    provenance.update(output_policy=ultimate_match.POLICY,length_reference_sha256=reference_hashes[dataset])
                matched_native = (native_mtp.enabled() and (args.output/"orth-reuse.json").is_file()
                                  and args.arm == "mtp3")
                if os.getenv("CORE_MTP_MATCH_LENGTH") == "1" and (args.arm == "orthrus" or matched_native):
                    reference_arm = "orthrus" if matched_native else "mtp3"
                    reference = (args.output / reference_arm / dataset / f"c{concurrency}.json").read_bytes()
                    report = json.loads(reference)
                    records = report["requests"]
                    if (report["provenance"]["output_policy"] != ("fixed_mtp_length" if matched_native else "natural")
                            or [(r["id"], len(r["tokens"])) for r in rows] !=
                               [(r["id"], r["prompt_tokens"]) for r in records]):
                        raise ValueError("MTP3 length reference differs from frozen input")
                    lengths = [r["completion_tokens"] for r in records]
                    if any(type(n) is not int or not 1 <= n <= max_tokens for n in lengths):
                        raise ValueError("Invalid reference output lengths")
                    rows = [dict(row, fixed_output_tokens=n) for row, n in zip(rows, lengths)]
                    provenance.update(output_policy="fixed_orth_length" if matched_native else "fixed_mtp_length",
                                      length_reference_sha256=digest(reference))
                if path.exists():
                    raw = path.read_bytes()
                    saved = json.loads(raw)
                    reused = (retake_baseline.entry(args.output, path.relative_to(args.output), raw, profile)
                              if args.arm == "mtp3" and profile else None)
                    if reused:
                        provenance = dict(provenance, core_profile=reused["profile"], launch=reused["launch"])
                    if saved["provenance"] != provenance:
                        raise ValueError(f"Saved configuration conflicts with {path}")
                    m64_dispatches += saved["summary"].get("eight_target_dispatches", 0)
                    print(f"Resume: {path}", flush=True)
                    continue
                print(f"{args.arm} {dataset} c{concurrency} ({len(rows)} requests)", flush=True)
                await cohort(client, args, rows[:max(2, concurrency)], concurrency,
                             min(64, max_tokens), fixture["eos"], progress=False)
                evidence = {} if audit else None
                if audit:
                    snapshot = args.output / f"{args.arm}-hbm-ready.json"
                    if snapshot.exists():
                        evidence["ready_hbm_mb"] = json.loads(snapshot.read_bytes())["cards"]
                    if args.arm == "orthrus":
                        graph = json.loads((args.output / "pypto-config.json").read_bytes())["orthrus"]
                        evidence.update(pool_pages=graph["pool_pages"], kv_bytes_per_rank=graph["kv_bytes_per_rank"])
                before = await counters(client, args.arm, profile, evidence) if args.arm != "ar" else {}
                task = asyncio.create_task(kv_audit.monitor(client, args.arm, evidence)) if audit else None
                try:
                    records, wall_s, peak = await cohort(client, args, rows, concurrency, max_tokens,
                                                        fixture["eos"], progress=True)
                finally:
                    if task is not None:
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                after = await counters(client, args.arm, profile, evidence) if args.arm != "ar" else {}
                optional = {"preemptions", "decode_grant_stalls"}
                stats = {key: after[key] - value for key, value in before.items()
                         if key in after or key not in optional}
                if args.arm != "ar" and (min(stats.values()) < 0 or not (0 < stats["rounds"] <= stats["proposed"])
                        or not (0 <= stats["accepted"] <= stats["proposed"])):
                    raise ValueError(f"{args.arm}: invalid or inactive speculation counters {stats}")
                if args.arm == "mtp3" and native_mtp.enabled():
                    if stats["proposed"] > 3 * stats["rounds"]:
                        raise ValueError("Native MTP3 proposed more than three drafts per round")
                if profile and args.arm == "orthrus":
                    if stats.get("nonfinite_fallbacks") or stats["proposed"] > profile["cap"] * stats["rounds"]:
                        raise ValueError(f"{dataset}: nonfinite fallback or proposals above the declared cap")
                if args.arm == "orthrus-m64":
                    if stats.get("nonfinite_fallbacks", 0) or stats.get("eight_tail_tokens", 0):
                        raise ValueError(f"{dataset}: invalid M64 shortlist or acceptance above seven")
                    m64_dispatches += stats.get("eight_target_dispatches", 0)
                if match_both and [(r["id"],r["completion_tokens"]) for r in records] != [(r["id"],r["fixed_output_tokens"]) for r in rows]:
                    raise ValueError("Fixed native output lengths differ")
                summary = summarize(records, wall_s, stats)
                summary["client_peak_in_flight"] = peak
                write_json(path, dict(provenance=provenance, model=model, health=health,
                                      summary=summary, requests=records, resources=evidence))
                accepted = summary["draft_accepted_per_round"]
                detail = f", {accepted:.2f} accepted/round" if accepted is not None else ""
                print(f"  {summary['tok_s']:.2f} tok/s{detail}", flush=True)

    if args.arm == "orthrus-m64" and not m64_dispatches:
        raise ValueError("No requests executed the physical M64 verifier")


def natural_ar_reference(reference, base, common, serial_hash):
    provenance = base["provenance"]
    dataset, active = provenance["dataset"], provenance["concurrency"]
    if provenance["output_policy"] != "fixed_ar_length" or provenance["length_reference_sha256"] != serial_hash:
        raise ValueError(f"{dataset} c{active}: natural AR does not match the saved length reference")
    path = reference / "ar" / dataset / f"c{active}.json"
    if not path.is_file():
        return {}
    ar = json.loads(path.read_bytes())
    expected = {key: provenance[key] for key in common}
    expected.update(arm="ar", output_policy="natural", length_reference_sha256=None)
    if any(ar["provenance"].get(key) != value for key, value in expected.items()):
        raise ValueError(f"{dataset} c{active}: incompatible natural AR reference settings")
    rows, target = ar["requests"], base["requests"]
    if [(x["id"], x["prompt_tokens"]) for x in rows] != [(x["id"], x["prompt_tokens"]) for x in target]:
        raise ValueError(f"{dataset} c{active}: incompatible natural AR reference requests")
    return dict(ar_natural_tok_s=ar["summary"]["tok_s"],
                ar_natural_output_tokens=ar["summary"]["output_tokens"],
                ar_natural_length_differences=sum(a["completion_tokens"] != b["completion_tokens"]
                                                 for a, b in zip(rows, target)))


def report(output, concurrency, smoke, include_m64=False, length_reference=None, core=None):
    table = []
    reuse_long_path = output / "long-mtp-reuse.json"
    reuse_long = json.loads(reuse_long_path.read_bytes()) if reuse_long_path.exists() else None
    common = ("fixture_sha256", "dataset", "concurrency", "smoke", "context",
              "max_tokens", "temperature", "top_p", "cards", "model_files", "host",
              "output_policy", "length_reference_sha256")
    names = ("gsm8k", "livecodebench") if smoke else DATASETS
    if core:
        data = (output / "fixture.json").read_bytes()
        fixture = json.loads(data)
        fixture_hash = digest(data)
        profile = core_profile.profile(core, concurrency, fixture)
        names = core_profile.datasets(fixture, profile, smoke)
        common += ("core_profile",)
    audit = core and profile.get("resource_audit")
    plan = json.loads((output / "kv-effective.json").read_bytes()) if audit else {}
    skipped = []
    for dataset in names:
        serial_hash = None
        if length_reference is not None:
            serial_hash = digest((length_reference / "ar" / dataset / "c1.json").read_bytes())
        for active in concurrency:
            if audit and f"{dataset}/c{active}" not in plan:
                continue
            if audit and plan[f"{dataset}/c{active}"]["status"] != "READY":
                skipped.append(f"{dataset}/c{active}")
                continue
            filename = Path(dataset) / f"c{active}.json"
            baseline_bytes = (output / "mtp3" / filename).read_bytes()
            base = json.loads(baseline_bytes)
            orth_bytes = (output / "orthrus" / filename).read_bytes()
            orthrus = json.loads(orth_bytes)
            orth_reused = reuse_orthrus.entry(output, Path("orthrus") / filename, orth_bytes, profile) if core else None
            compared = common
            retaken = retake_baseline.entry(output, Path("mtp3") / filename, baseline_bytes, profile) if core else None
            baseline_profile = profile if core else None
            if retaken:
                compared = tuple(key for key in common if key != "core_profile")
                baseline_profile = retaken["profile"]
                if base["provenance"]["launch"] != retaken["launch"]:
                    raise ValueError("Reused MTP3 launch differs from receipt")
            if reuse_long:
                compared = tuple(key for key in common if key != "core_profile")
                if (not core or profile["cap"] not in (7, 15) or reuse_long["profile"] != dict(profile, cap=22-profile["cap"])
                        or reuse_long["reports"][str(Path("mtp3") / filename)] != digest(baseline_bytes)):
                    raise ValueError(f"Invalid reused MTP3 for {dataset} c{active}")
            if orth_reused:
                compared = tuple(key for key in compared if key != "core_profile")
                if orthrus["provenance"]["launch"] != orth_reused["launch"]:
                    raise ValueError("Reused Orthrus launch differs from receipt")
            if os.getenv("CORE_MTP_MATCH_LENGTH") == "1":
                if orth_reused:
                    valid_reference = (base["provenance"]["output_policy"] == "fixed_orth_length"
                                       and base["provenance"]["length_reference_sha256"] == digest(orth_bytes))
                else:
                    valid_reference = (base["provenance"]["output_policy"] == "natural"
                                       and orthrus["provenance"]["length_reference_sha256"] == digest(baseline_bytes))
                if (not valid_reference or orthrus["provenance"]["output_policy"] != "fixed_mtp_length"
                        or [r["completion_tokens"] for r in base["requests"]] !=
                           [r["completion_tokens"] for r in orthrus["requests"]]):
                    raise ValueError("MTP3 matched output lengths not satisfied")
                compared = tuple(k for k in compared if k not in ("output_policy", "length_reference_sha256"))
            if any(base["provenance"][k] != orthrus["provenance"][k] for k in compared):
                raise ValueError(f"Unmatched settings for {dataset} c{active}")
            left, right = base["requests"], orthrus["requests"]
            matched_rows_for_audit = None
            if core and profile.get("matched_native_both"):
                native_header = dict(base["provenance"],core_profile=profile)
                matched_rows_for_audit, ref_hash = ultimate_match.validate_reference(ultimate_match.ref_path(output,dataset),dataset,fixture["rows"][dataset],native_header,base["provenance"]["launch"])
                ultimate_match.check_results(base,orthrus,matched_rows_for_audit,ref_hash)
            if [x["id"] for x in left] != [x["id"] for x in right]:
                raise ValueError(f"Unmatched requests for {dataset} c{active}")
            row = dict(dataset=dataset, concurrency=active, requests=len(left))
            if core:
                if (base["provenance"]["core_profile"] != (reuse_long["profile"] if reuse_long else baseline_profile)
                        or orthrus["provenance"]["core_profile"] != (orth_reused["profile"] if orth_reused else profile)):
                    raise ValueError("Results from a different serving profile")
                row.update(profile)
            for prefix, result in (("mtp3", base), ("orthrus", orthrus)):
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
            if audit:
                inputs = matched_rows_for_audit if matched_rows_for_audit is not None else fixture["rows"][dataset]
                if smoke:
                    inputs = inputs[:active]
                if (base["provenance"]["fixture_sha256"] != fixture_hash
                        or any([(r["id"], r["prompt_tokens"]) for r in records] !=
                               [(r["id"], len(r["tokens"])) for r in inputs] for records in (left, right))):
                    raise ValueError(f"{dataset} c{active}: input records differ from fixture")
                kv_audit.audit(row, base, orthrus, inputs)
                if "sampled_process_peak_hbm_gib" in orthrus["resources"]:
                    row["orthrus_sampled_process_peak_hbm_gib"] = orthrus["resources"]["sampled_process_peak_hbm_gib"]
                if row["resource_status"] != "PASS":
                    row["orthrus_vs_mtp3_pct"] = None
            ar_path = output / "ar" / dataset / f"c{active}.json"
            if ar_path.is_file():
                ar = json.loads(ar_path.read_bytes())
                if any(ar["provenance"][k] != base["provenance"][k] for k in common):
                    raise ValueError(f"Unmatched AR settings for {dataset} c{active}")
                if [x["id"] for x in ar["requests"]] != [x["id"] for x in left]:
                    raise ValueError(f"Unmatched AR requests for {dataset} c{active}")
                row.update({f"ar_{k}": v for k, v in ar["summary"].items()})
                row["orthrus_vs_ar_pct"] = (row["orthrus_tok_s"] / row["ar_tok_s"] - 1) * 100
            if length_reference is not None:
                row.update(natural_ar_reference(length_reference, base, common, serial_hash))
            if include_m64 and active == 8:
                path = output / "orthrus-m64" / dataset / "c8.json"
                narrow = json.loads(path.read_bytes())
                if any(narrow["provenance"][k] != orthrus["provenance"][k] for k in common):
                    raise ValueError(f"Unmatched M64 settings for {dataset} c8")
                # The two PyPTO arms differ only by the verifier selected in the same overlay.
                if narrow["provenance"]["launch"].replace("/orthrus-m64/", "/orthrus/") != orthrus["provenance"]["launch"]:
                    raise ValueError(f"{dataset}: M64 requires the same source, runtime and head as full K16")
                narrow_requests = narrow["requests"]
                if [x["id"] for x in narrow_requests] != [x["id"] for x in right]:
                    raise ValueError(f"Unmatched M64 requests for {dataset} c8")
                row.update({f"orthrus_m64_{key}": value for key, value in narrow["summary"].items()})
                row["m64_vs_mtp3_pct"] = 100 * (row["orthrus_m64_tok_s"] / row["mtp3_tok_s"] - 1)
                row["m64_vs_full_pct"] = 100 * (row["orthrus_m64_tok_s"] / row["orthrus_tok_s"] - 1)
                row["m64_vs_full_length_differences"] = sum(
                    a["completion_tokens"] != b["completion_tokens"] for a, b in zip(narrow_requests, right))
                row["m64_vs_full_token_id_differences"] = sum(
                    a["output_ids_sha256"] != b["output_ids_sha256"] for a, b in zip(narrow_requests, right))
            row["ar_display"] = f"{row['ar_tok_s']:.2f}" if "ar_tok_s" in row else "—"
            table.append(row)
    fields = list(dict.fromkeys(key for row in table for key in row))
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    output_policy = "按串行 AR 的逐题输出长度生成，忽略 EOS" if length_reference else "自然 EOS"
    if core and profile.get("matched_native_both"):
        output_policy = "两端忽略 EOS，按同一原生 MTP3 自然输出长度向量逐题等长"
    if os.getenv("CORE_MTP_MATCH_LENGTH") == "1":
        output_policy = ("原生 MTP3 按阶段 1 已冻结的 Orthrus 逐题输出长度生成，忽略 EOS；复用阶段 1 Orthrus 实测"
                         if (output/"orth-reuse.json").is_file() else
                         "Orthrus 按同并发 MTP3 自然 EOS 逐题长度生成；MTP3 沿用原自然 EOS 计时")
    lines = ["# TP4 Qwen3.8-27B SSE", "", output_policy, ""]
    if core:
        lines.extend([f"K16，每轮最多验证 {profile['cap']} 个候选，{profile['slots']} 槽，"
                      f"Dual-View {'开启' if profile['dual'] else '关闭'}。"
                      f"上下文 {profile['context']}，输出上限 {32 if smoke else profile['output']}。", ""])
    retake_path = output / "retake-mtp-reuse.json"
    if retake_path.exists():
        receipt = json.loads(retake_path.read_bytes())
        lines.extend([f"复用 {len(receipt['reports'])} 个同题同卡 MTP3 测点，来源 `{receipt['source']}`。", ""])
    if reuse_long:
        lines.extend([f"MTP3 吞吐沿用同题同卡基线 `{reuse_long['source']}`。", ""])
    reuse_path = output / "baseline-reuse.json"
    if reuse_path.is_file():
        reuse = json.loads(reuse_path.read_bytes())
        if reuse["mtp3"] == "reused":
            lines.extend([f"基线复用目录 `{reuse['source']}`。", ""])
        ar_note = "AR 吞吐来自历史记录。" if reuse["ar"] == "historical" else "等长组沿用自然结束的逐题 AR 长度。"
        lines.extend([ar_note, ""])
    ar_columns = []
    if not core and (length_reference is None or any("ar_tok_s" in row for row in table)):
        ar_columns.append(("AR tok/s", "ar_tok_s"))
    if length_reference is not None:
        ar_columns.append(("AR 自然结束参考 tok/s", "ar_natural_tok_s"))
        lines.extend([
            f"AR 自然结束参考取自 `{length_reference}`。该列按自然 EOS 测得，C4/C8 的逐题长度可能与等长目标不同，差异数见 CSV。",
            "",
        ])
    ar_titles = "".join(f" {title} |" for title, _ in ar_columns)
    ar_align = " ---: |" * len(ar_columns)
    lines.extend([
        f"| 数据集 | 并发 | 请求 |{ar_titles} MTP3 tok/s | Orthrus tok/s | Orthrus vs MTP3 | MTP3 接受/轮 | Orthrus 接受/轮 | 输出长度不同 |",
        f"| --- | ---: | ---: |{ar_align} ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in table:
        gain = row["orthrus_vs_mtp3_pct"]
        gain_display = "待复核" if gain is None else f"{gain:+.2f}%"
        ar_values = "".join(f" {row[key]:.2f} |" if key in row else " — |" for _, key in ar_columns)
        lines.append(
            "| {dataset} | {concurrency} | {requests} |{ar_values} {mtp3_tok_s:.2f} | {orthrus_tok_s:.2f} | "
            "{gain_display} | {mtp3_draft_accepted_per_round:.2f} | "
            "{orthrus_draft_accepted_per_round:.2f} | {output_length_differences} |".format(ar_values=ar_values, gain_display=gain_display, **row))
    if audit:
        review = [r for r in table if r["resource_status"] != "PASS"]
        status = "SKIPPED_KV" if not table else "REVIEW" if review else "PARTIAL" if skipped else "PASS"
        (output / "resource-status.txt").write_text(status + "\n")
        lines.extend(["", "## 资源核对", "",
                      (f"原生 PyPTO MTP3 与 Orthrus 单步预算均为 {profile['step']}，共同 KV 准入预算 {profile['kv']}。"
                       if native_mtp.enabled() else f"vLLM 单步预算 {profile['vllm_step']}，PyPTO 单步预算 {profile['step']}。")
                      + "有效分页、KV 估算需求、抢占、容量回退、在途和服务采样见 summary.csv。"
                      "显存快照在计时外采集，未测峰值。缺测或需复核的行不报相对收益。", ""])
        lines.extend(f"- {r['dataset']} C{r['concurrency']} 需复核，{r['resource_notes']}" for r in review)
        lines.extend(f"- {cell} 两端跳过，{plan[cell]['reason']}（需求 {plan[cell]['required_tokens']}，预算 {plan[cell]['budget']}）"
                     for cell in skipped)
    if include_m64:
        lines += [
            "", "## C8 物理 M64 验证对照", "",
            "两档使用同一个 K16 head。M64 在八路路由上每条最多送验 7 个候选，保留低并发路由。",
            "全宽组的截短损失按同一锚点计算，等于每轮接受数超出 7 的部分之和。",
            "",
            "| 数据集 | MTP3 tok/s | 完整验证 tok/s | M64 tok/s | M64 vs MTP3 | M64 vs 完整 | 完整／M64 接受数 | 全宽超过 7 的八路请求轮次 | 截短少接受 token | M64 验证调用 | 两档输出长度不同 | 两档输出 token ID 不同 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in table:
            if row["concurrency"] != 8:
                continue
            lines.append(
                "| {dataset} | {mtp3_tok_s:.2f} | {orthrus_tok_s:.2f} | {orthrus_m64_tok_s:.2f} | "
                "{m64_vs_mtp3_pct:+.2f}% | {m64_vs_full_pct:+.2f}% | "
                "{orthrus_draft_accepted_per_round:.2f}／{orthrus_m64_draft_accepted_per_round:.2f} | "
                "{orthrus_eight_tail_rounds}/{orthrus_eight_request_rounds} | {orthrus_eight_tail_tokens} | "
                "{orthrus_m64_eight_target_dispatches} | {m64_vs_full_length_differences} | "
                "{m64_vs_full_token_id_differences} |".format(**row))
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output / "summary.md", flush=True)


def parse_concurrency(value, allow_wide=False):
    counts = tuple(map(int, value.split(",")))
    allowed = set(range(1, 9)) | ({16, 32} if allow_wide else set())
    if len(set(counts)) != len(counts) or not set(counts) <= allowed:
        raise argparse.ArgumentTypeError(f"Choose distinct concurrency values in {sorted(allowed)}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(*ARMS, "ar", "report"))
    parser.add_argument("--replay-383", action="store_true")
    parser.add_argument("--include-m64", action="store_true", help="Include the physical M64 C8 comparison")
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--length-reference", type=Path, help="Natural DeepSpec result directory with serial AR outputs")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--core", choices=core_profile.SUITES)
    parser.add_argument("--concurrency", default="1,2,4,8")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--url", default="http://127.0.0.1:18761")
    parser.add_argument("--model-name", default="qwen38-tp4")
    parser.add_argument("--cards", default=os.environ.get("NPU_DEVICES", "4,5,6,7"))
    parser.add_argument("--orthrus-runtime-devices", help="Logical device IDs reported by Orthrus inside its container")
    parser.add_argument("--ready-timeout", type=int, default=1800)
    parser.add_argument("--server-pid", type=int)
    parser.add_argument("--launch-identity", default="manual")
    args = parser.parse_args()
    args.concurrency = parse_concurrency(args.concurrency, allow_wide=bool(args.core))
    if args.replay_383 and (args.action != "orthrus" or args.core != "w8" or list(args.concurrency) != [1]
                            or args.smoke or not args.launch_identity.endswith("/diagnostic-trace")):
        parser.error("Expected a dedicated C1 W8 diagnostic")
    if args.core and (args.action not in ("mtp3", "orthrus", "report") or args.length_reference or args.include_m64):
        parser.error("Core measurements use natural EOS with MTP3 and Orthrus only")
    if args.action == "report":
        report(args.output, args.concurrency, args.smoke, args.include_m64, args.length_reference, args.core)
    else:
        if args.fixture is None:
            parser.error("--fixture is required for benchmarking")
        args.arm = args.action
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
