"""Summarize paired DeepSpec runs by dataset, concurrency, and repeat."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import fmean, median

from benchmark import metrics
from prepare_data import DEEPSPEC_COUNTS, DEEPSPEC_HASHES, DEEPSPEC_REV, DEEPSPEC_SEED


def arm_labels(config):
    width, candidates = config["width"], config["candidates"]
    suffix = f"/{candidates}" if candidates != width - 1 else ""
    return {"ar": "AR", "mtp": "MTP3", "fixed": f"Orthrus K{width}{suffix}"}


def load_run(root):
    report = json.loads((root / "report.json").read_text())
    config = report["config"]
    concurrency = config["concurrency"]
    k8 = (config["width"], config["candidates"]) == (8, 7)
    k16 = (config["width"], config["candidates"], concurrency) == (16, 15, 1)
    k32 = config["width"] == 32 and config["candidates"] in (7, 15, 31) and concurrency == 1
    if (not report["complete"] or report.get("deepspec_revision") != DEEPSPEC_REV
            or not config["mtp"] or config["layers"] or config["temperature"]
            or concurrency not in (1, 2, 4) or not (k8 or k16 or k32)
            or report["arm_settings"]["fixed"]["verify_rows"] != (16 if k16 else 8)):
        raise ValueError("Expected a complete paired DeepSpec inference report")
    workload = json.loads((root / "workload.json").read_text())
    sampling = workload.get("sampling")
    official_sample = config["stream"] == "official"
    if official_sample and (
            not sampling or sampling != report.get("sampling") or sampling["profile"] != "official"
            or sampling["seed"] != DEEPSPEC_SEED or sampling["limit"] != config["official_limit"]):
        raise ValueError("Missing or inconsistent DeepSpec sampling manifest")
    prompts = defaultdict(list)
    for wave in workload["stream"]:
        if not 1 <= len(wave) <= concurrency or any(row["domain"] != wave[0]["domain"] for row in wave):
            raise ValueError("Expected homogeneous request waves")
        prompts[wave[0]["domain"]].append(wave)
    for name, expected_hash in DEEPSPEC_HASHES.items():
        if report["dataset_hashes"][f"deepspec-{name}.jsonl"] != expected_hash:
            raise ValueError(f"Unexpected {name} prompt revision")
    datasets = tuple(config.get("deepspec_datasets") or DEEPSPEC_HASHES)
    flattened = {name: [row for wave in waves for row in wave] for name, waves in prompts.items()}
    if set(flattened) != set(datasets) or (official_sample and set(sampling["coverage"]) != set(datasets)):
        raise ValueError("Incomplete or duplicate DeepSpec prompt coverage")
    for name, rows in flattened.items():
        wave_sizes = list(map(len, prompts[name]))
        if any(size != concurrency for size in wave_sizes[:-1]):
            raise ValueError(f"Partial wave before the end of {name}")
        if official_sample:
            coverage = sampling["coverage"][name]
            target = DEEPSPEC_COUNTS[name]
            selected = min(target, sampling["limit"] or target)
            skipped = coverage["over_context"]
            if (coverage["official"] != target or coverage["selected"] != selected
                    or coverage["eligible"] != selected - len(skipped)
                    or any(row["input_tokens"] <= sampling["max_input_tokens"] for row in skipped)):
                raise ValueError(f"Inconsistent sampling coverage for {name}")
            expected = coverage["eligible"]
        else:
            expected = config["stream"]
        if len(rows) != expected or len({row["id"] for row in rows}) != expected:
            raise ValueError(f"Incomplete or duplicate DeepSpec prompts for {name}")

    repeats = [report, *report.get("repeats", [])]
    if len(repeats) != config.get("repeats", 1):
        raise ValueError("Incomplete DeepSpec repeats")
    measured = []
    for repeat in repeats:
        arms = {}
        for arm in arm_labels(config):
            phase = repeat["phases"][f"{arm}_stream"]
            actual = [[req["id"] for req in wave["requests"]] for wave in phase["batches"]]
            if config.get("serving_stream"):
                expected = [[row["id"] for row in flattened[name]] for name in datasets]
            else:
                expected = [[row["id"] for row in wave] for wave in workload["stream"]]
            if actual != expected:
                raise ValueError(f"Unpaired request groups for {arm}")
            by_domain = defaultdict(list)
            for wave in phase["batches"]:
                by_domain[wave["domain"]].append(wave)
            arms[arm] = by_domain
        measured.append(arms)
    return report, flattened, measured


def dataset_rows(report, measured, name, repeat):
    config = report["config"]
    labels = arm_labels(config)
    batches = {arm: [wave for run in measured for wave in run[arm][name]] for arm in labels}
    totals = {arm: metrics(waves) for arm, waves in batches.items()}
    requests = {arm: [req for wave in waves for req in wave["requests"]] for arm, waves in batches.items()}
    reference = requests["ar"]
    reference_ids = [row["id"] for row in reference]
    mismatches = {}
    for arm, values in requests.items():
        if [row["id"] for row in values] != reference_ids:
            raise ValueError(f"Unpaired {name} requests for {arm}")
        mismatches[arm] = sum(a["tokens"] != b["tokens"] for a, b in zip(reference, values))
    pins = report["source_pins"]
    native_pin = pins.get("native", pins["qwen"])
    rows = []
    for arm, label in labels.items():
        m = totals[arm]
        c = m["counters"]
        rounds = c["decode_rounds"]
        request_rounds = c.get("decode_request_rounds", rounds)
        lengths = [len(request["tokens"]) for request in requests[arm]]
        decode_tokens = sum(max(0, length - 1) for length in lengths)
        speed = m["output_tok_s"]
        vs_ar = None if mismatches[arm] else 100 * (speed / totals["ar"]["output_tok_s"] - 1)
        vs_mtp = None if mismatches[arm] or mismatches["mtp"] else 100 * (speed / totals["mtp"]["output_tok_s"] - 1)
        conc = report["config"]["concurrency"]
        ttft = [req["ttft_ms"] for req in requests[arm] if req["ttft_ms"] is not None]
        tpot = [req["tpot_ms"] for req in requests[arm] if req["tpot_ms"] is not None]
        rows.append(dict(
            ttft_mean_ms=fmean(ttft) if ttft else None, ttft_p50_ms=median(ttft) if ttft else None,
            tpot_mean_ms=fmean(tpot) if tpot else None, tpot_p50_ms=median(tpot) if tpot else None,
            concurrency=conc, repeat=repeat, dataset=name, arm=label,
            serving_sha=pins["qwen"] if arm == "fixed" else native_pin,
            draft_width=config["width"] if arm == "fixed" else None,
            max_candidates=report["arm_settings"][arm]["candidates"],
            verifier_rows=report["arm_settings"]["fixed"]["verify_rows"] if arm == "fixed" else None,
            requests=m["requests"], output_tokens=m["output_tokens"], wall_seconds=m["seconds"],
            output_tokens_p50=median(lengths),
            output_cap_hits=sum(request["finish_reason"] == "length" for request in requests[arm]),
            tok_s=speed, vs_ar_pct=vs_ar, vs_mtp_pct=vs_mtp,
            decode_rounds=rounds, decode_request_rounds=request_rounds,
            decode_output_tokens=decode_tokens, accepted=c["accepted"], proposed=c["proposed"],
            accepted_candidates_per_round=c["accepted"] / request_rounds if arm != "ar" and request_rounds else None,
            acceptance=m["candidate_acceptance"],
            accepted_length_including_bonus=decode_tokens / request_rounds if arm != "ar" and request_rounds else None,
            decode_output_tok_s=decode_tokens / (c["decode_round_ns"] / 1e9) if c["decode_round_ns"] else None,
            draft_ms_per_decode_round=c["decode_draft_ns"] / rounds / 1e6 if c["decode_draft_ns"] and rounds else None,
            target_ms_per_decode_round=c["decode_target_ns"] / rounds / 1e6 if rounds else None,
            decode_ms_per_round=c["decode_round_ns"] / rounds / 1e6 if rounds else None,
            flow_ms_per_decode_round=m["seconds"] * 1000 / rounds if rounds else None,
            mixed_decode_steps=c.get("mixed_decode_steps"),
            full_decode_batches=c.get(f"decode_batch_{conc}"),
            full_draft_batches=c.get(f"draft_batch_{conc}") if arm == "fixed" else None,
            verify_calls_per_draft_round=m.get("verify_calls_per_draft_round"), greedy_mismatches=mismatches[arm],
            ttft_p95_ms=m["ttft_p95_ms"], tpot_p95_ms=m["tpot_p95_ms"]))
    return rows


def fmt(value):
    return "—" if value is None else f"{value:.2f}"


def render(report, measured):
    config = report["config"]
    conc = config["concurrency"]
    pins = report["source_pins"]
    input_cap = config.get("max_input_tokens") or config["context"] - config["max_tokens"]
    lines = [
        f"## Concurrency {conc}",
        "",
        f"AR/MTP3 `{pins.get('native', pins['qwen'])}` · Orthrus `{pins['qwen']}` "
        f"· TP{report['tp']} · cards {report['physical_devices']}.",
        f"Context {config['context']} · input cap {input_cap} · output cap {config['max_tokens']} "
        f"· {len(measured)} repeat(s) · greedy.",
        f"Orthrus block {config['width']} · max candidates {config['candidates']} · "
        f"{report['arm_settings']['fixed']['verify_rows']} verifier rows per call.",
        ("Streaming SSE over local HTTP, with a new request sent when a slot frees. "
         "Throughput includes prefill. TTFT and TPOT are measured by the client."
         if config.get("serving_stream") else
         "End-to-end tok/s divides total emitted tokens by total request-wave wall time, including prefill."),
        "Decode-active measurements include mixed steps when prefill and decode share a batch.",
        "Accepted candidates per round and committed tokens per round use request decode rounds.",
        "MTP3 target execution includes fused drafting. Detailed timing and batch counters are in results.csv.",
        "",
        "| Dataset | Arm | E2E tok/s by repeat | E2E tok/s | vs AR % | vs MTP3 % | "
        "Draft accepted/request round | TTFT p95 ms | TPOT p95 ms | Cap hits | AR mismatches |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if config.get("serving_stream"):
        schedule = ", ".join(f"{label} {'async' if report['arm_settings'][arm]['async_scheduling'] else 'sync'}"
                             for arm, label in arm_labels(config).items())
        lines.insert(5, f"Engine scheduling · {schedule}.")
    if config.get("one_pass_k16"):
        lines.insert(5, "Orthrus uses one-pass linear K16 verification. AR and MTP3 timings are reused.")
    if scheduler := report.get("scheduler"):
        chunk = scheduler["long_prefill_token_threshold"]
        prefill = f"at most {chunk} tokens per request per step" if chunk else "batch-budget driven"
        lines.insert(5, f"Prefill {prefill} · step budget {scheduler['max_num_batched_tokens']} tokens.")
    if config["stream"] == "official":
        coverage = report["sampling"]["coverage"]
        selected = sum(row["selected"] for row in coverage.values())
        eligible = sum(row["eligible"] for row in coverage.values())
        counts = ", ".join(f"{name} {row['eligible']}/{row['selected']}" for name, row in coverage.items())
        lines.insert(5, f"Official-source prompts within budget {eligible}/{selected}. {counts}.")
    else:
        lines.insert(5, f"{config['stream']} prompts per dataset.")
    rows = []
    for name in report["config"].get("deepspec_datasets") or DEEPSPEC_HASHES:
        individual = [dataset_rows(report, [run], name, i) for i, run in enumerate(measured, 1)]
        pooled = dataset_rows(report, measured, name, "all")
        rows.extend(pooled)
        if len(measured) > 1:
            for repeat in individual:
                rows.extend(repeat)
        for index, row in enumerate(pooled):
            speeds = " / ".join(fmt(repeat[index]["tok_s"]) for repeat in individual)
            lines.append(f"| {name} | {row['arm']} | {speeds} | {fmt(row['tok_s'])} | "
                         f"{fmt(row['vs_ar_pct'])} | {fmt(row['vs_mtp_pct'])} | "
                         f"{fmt(row['accepted_candidates_per_round'])} | {fmt(row['ttft_p95_ms'])} | "
                         f"{fmt(row['tpot_p95_ms'])} | {row['output_cap_hits']}/{row['requests']} | "
                         f"{row['greedy_mismatches']} |")
    if any(row["greedy_mismatches"] for row in rows):
        lines += ["", "Speedups are omitted for pairs with divergent greedy outputs."]
    return rows, lines


def summarize(root, concurrency_levels=(), widths=()):
    if widths:
        runs = [load_run(root / f"k{width}") for width in widths]
    elif concurrency_levels:
        runs = [load_run(root / f"c{size}") for size in concurrency_levels]
    else:
        runs = [load_run(root)]
    reference, prompts, _ = runs[0]
    rows, lines = [], ["# Qwen3.8-27B · DeepSpec prompts", ""]
    for index, (report, workload, measured) in enumerate(runs):
        if concurrency_levels and report["config"]["concurrency"] != concurrency_levels[index]:
            raise ValueError("Report concurrency differs from its matrix directory")
        if widths and report["config"]["width"] != widths[index]:
            raise ValueError("Report draft width differs from its directory")
        for key in ("model_hashes", "head_hashes", "tp", "source_pins", "packages", "host", "physical_devices",
                    "image_id", "scheduler", "sampling", "gdn_prefill_patch", "arm_settings"):
            expected = reference.get(key)
            actual = report.get(key)
            if key == "scheduler" and expected and actual:
                expected = {k: v for k, v in expected.items() if k != "max_num_seqs"}
                actual = {k: v for k, v in actual.items() if k != "max_num_seqs"}
            if widths and key == "arm_settings":
                expected = {k: v for k, v in expected.items() if k != "fixed"}
                actual = {k: v for k, v in actual.items() if k != "fixed"}
            if actual != expected:
                raise ValueError(f"Matrix has different {key}")
        for key in ("context", "max_tokens", "max_input_tokens", "stream", "seed", "repeats", "official_limit", "deepspec_datasets", "serving_stream", "width", "candidates"):
            if widths and key in ("width", "candidates"):
                continue
            if reference["config"].get(key) != report["config"].get(key):
                raise ValueError(f"Matrix has different {key}")
        if workload != prompts:
            raise ValueError("Matrix has different input tokens or per-dataset order")
        current_rows, current_lines = render(report, measured)
        if widths:
            current_lines[0] = f"## K{widths[index]}"
            if index:
                current_rows = [row for row in current_rows if row["draft_width"] is not None]
        rows.extend(current_rows)
        lines.extend([*current_lines, ""])
    with (root / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (root / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--matrix", nargs="*", type=int, choices=(1, 2, 4),
                      help="Concurrency directories to combine (default for --matrix: 1 2 4)")
    mode.add_argument("--widths", nargs="*", type=int, choices=(8, 16, 32),
                      help="Draft-width directories to combine (default for --widths: 8 16 32)")
    args = parser.parse_args()
    concurrency_levels = () if args.matrix is None else args.matrix or (1, 2, 4)
    widths = () if args.widths is None else args.widths or (8, 16, 32)
    summarize(args.root, concurrency_levels, widths)
