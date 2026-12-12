"""Build a three-arm report from validated AIPerf integer-token replays."""

import argparse
from hashlib import sha256
import json
import math
import re
from pathlib import Path


ARMS = ("ar", "orthrus", "mtp3")


def read_json(path):
    return json.loads(path.read_bytes())


def deployment_records(roots, plans, required):
    fields = ("host", "physical_cards", "tp", "dp", "pd_mode", "model_index_sha256", "tokenizer_sha256")
    records = {}
    for arm, root in roots.items():
        digest = plans[arm].get("deployment_sha256")
        if digest is None:
            continue
        raw = (root / "deployment.json").read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Deployment record was modified: {arm}")
        record = json.loads(raw)
        cards = record.get("physical_cards")
        if (record.get("arm") != arm or record.get("tp") != 4 or record.get("dp") != 1
                or not all(record.get(field) for field in fields)
                or not isinstance(cards, list) or len(cards) != 4
                or not all(type(card) is int and card >= 0 for card in cards)
                or len(set(cards)) != 4
                or not isinstance(record.get("software"), str) or not record["software"].strip()):
            raise ValueError(f"Invalid TP4 deployment record: {arm}")
        for field in ("model_index_sha256", "tokenizer_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", record[field]):
                raise ValueError(f"Invalid {field}: {arm}")
        if arm == "orthrus" and not re.fullmatch(r"[0-9a-f]{64}", record.get("head_sha256", "")):
            raise ValueError("Orthrus deployment record requires the evaluated head fingerprint")
        records[arm] = record
    if (required or records) and set(records) != set(ARMS):
        raise ValueError("All three runs must provide a deployment record")
    if records and any(any(record[key] != records["ar"][key] for key in fields)
                       for record in records.values()):
        raise ValueError("The three deployments must use the same host, cards, TP/DP, P/D mode and model")
    return records


def slo_report(path, count, slo, elapsed):
    if not path.is_file():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    valid = [row for row in rows if row["metadata"]["phase_kind"] == "profiling"]
    if len(valid) != count:
        return None
    eligible = passed = 0
    for row in valid:
        if row["metadata"].get("was_cancelled", False):
            return None
        metrics = row["metrics"]
        if metrics.get("output_sequence_length", {}).get("value", 0) < 2:
            continue
        values = [metrics.get(metric, {}) for metric in slo]
        if any(value.get("unit") != "ms" or type(value.get("value")) not in (int, float)
               or not math.isfinite(value["value"]) for value in values):
            return None
        eligible += 1
        passed += all(value["value"] <= limit for value, limit in zip(values, slo.values(), strict=True))
    return dict(requests_per_second=passed / elapsed, requests_meeting_slo=passed,
                requests_with_tpot=eligible)


def read_case(root, label, plan, slo, warmup_wave):
    cell = root / label
    payload = (cell / "inputs.json").read_bytes()
    if sha256(payload).hexdigest() != plan["payload_sha256"]:
        raise ValueError(f"Request payload was modified: {cell}")
    requests = json.loads(payload)["data"]
    warmup = plan.get("warmup")
    if (warmup is not None) != warmup_wave:
        raise ValueError(f"Unrecorded warmup protocol: {cell}")
    if warmup_wave:
        raw = (cell / "warmup-inputs.json").read_bytes()
        warmup_rows = json.loads(raw)["data"]
        prefix = plan.get("prefix_tokens")
        if prefix is None:
            expected_rows = requests[:plan["concurrency"]]
        else:
            seed = requests[0]["payloads"][0]["prompt"][:prefix]
            expected_rows = [dict(session_id="seed", payloads=[
                dict(requests[0]["payloads"][0], prompt=seed, max_tokens=1)
            ])]
            if any(row["payloads"][0]["prompt"][:prefix] != seed for row in requests):
                raise ValueError(f"Requests lack the recorded common prefix: {cell}")
        if (sha256(raw).hexdigest() != warmup["payload_sha256"]
                or warmup_rows != expected_rows or warmup["requests"] != len(expected_rows)):
            raise ValueError(f"Warmup payload differs from the benchmark plan: {cell}")
    for row in requests:
        for entry in row["payloads"]:
            entry.pop("model")

    receipt_path = cell / "validation.json"
    receipt = read_json(receipt_path) if receipt_path.is_file() else {}
    metrics_path = cell / "aiperf" / "profile_export_aiperf.json"
    metrics = read_json(metrics_path) if metrics_path.is_file() else {}
    rates = metrics.get("output_token_throughput", {})
    tokens_per_second = rates.get("avg") if rates.get("unit") == "tokens/sec" else None
    valid = (receipt.get("passed") is True and type(tokens_per_second) in (int, float)
             and math.isfinite(tokens_per_second) and tokens_per_second > 0)
    if warmup_wave:
        warmup_receipt = receipt.get("warmup", {})
        valid = (valid and warmup_receipt.get("passed") is True
                 and warmup_receipt.get("completed") == warmup["requests"]
                 and warmup_receipt.get("input_tokens") == warmup["input_tokens"])
    goodput = None
    if slo and valid:
        # Use the same observation window as AIPerf's output throughput.
        elapsed = receipt["output_tokens"] / tokens_per_second
        goodput = slo_report(cell / "aiperf" / "profile_export.jsonl", plan["requests"], slo, elapsed)
        valid = goodput is not None
    summary = dict(valid=valid, receipt=receipt,
                   output_tokens_per_second=tokens_per_second if valid else None)
    if slo:
        summary["goodput"] = goodput
    for key, metric in (("ttft_ms", "time_to_first_token"), ("tpot_ms", "inter_token_latency"),
                        ("chunk_interval_ms", "inter_chunk_latency"),
                        ("end_to_end_ms", "request_latency")):
        statistics = metrics.get(metric, {})
        if statistics.get("unit") == "ms":
            summary[key] = {p: statistics[p] for p in ("p50", "p95", "p99") if p in statistics}
    return requests, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ARMS:
        parser.add_argument(f"--{arm}", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-complete-fixture", action="store_true",
                        help="Require results for every cell defined in the replay fixture")
    parser.add_argument("--require-warmup-wave", action="store_true",
                        help="Require a matching, validated warmup wave before each cell")
    parser.add_argument("--require-deployment-records", action="store_true",
                        help="Check same host, physical cards, topology and model fingerprints")
    args = parser.parse_args()
    roots = {arm: getattr(args, arm) for arm in ARMS}
    plans = {arm: read_json(root / "plan.json") for arm, root in roots.items()}
    try:
        deployments = deployment_records(roots, plans, args.require_deployment_records)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    reference = plans["ar"]
    slo = reference.get("slo_ms", {})
    warmup_wave = reference.get("warmup_wave", False)
    if args.require_warmup_wave and warmup_wave is not True:
        parser.error("The three runs must prewarm each cell")
    for plan in plans.values():
        if plan.get("warmup_wave", False) != warmup_wave:
            parser.error("The three runs must use the same warmup protocol")
        if list(plan["cells"]) != list(reference["cells"]):
            parser.error("The three runs must execute cells in the same order")
        if plan["fixture_sha256"] != reference["fixture_sha256"] or plan["cells"].keys() != reference["cells"].keys():
            parser.error("The three runs must use the same immutable fixture and cells")
        if plan.get("slo_ms", {}) != slo:
            parser.error("The three runs must use the same goodput SLOs")
        if args.require_complete_fixture:
            fixture_cells = plan.get("fixture_cells")
            if not fixture_cells or fixture_cells != reference.get("fixture_cells"):
                parser.error("All three plans must record the same complete fixture cells")
    missing = []
    if args.require_complete_fixture:
        missing = sorted(set(reference["fixture_cells"]) - reference["cells"].keys())

    cells = {}
    invalid = []
    for label, expected in reference["cells"].items():
        records, requests_by_arm = {}, {}
        for arm, root in roots.items():
            plan = plans[arm]["cells"][label]
            if any(plan.get(key) != expected.get(key) for key in ("requests", "concurrency", "output", "prefix_tokens")):
                parser.error(f"Request count, concurrency or output cap differs in {label}")
            requests_by_arm[arm], records[arm] = read_case(root, label, plan, slo, warmup_wave)
            if requests_by_arm[arm] != requests_by_arm["ar"]:
                parser.error(f"Request IDs, order or generation parameters differ in {label}")
        gains = {}
        if records["orthrus"]["valid"]:
            throughput = records["orthrus"]["output_tokens_per_second"]
            for arm in ("ar", "mtp3"):
                if records[arm]["valid"]:
                    gains[arm] = 100 * (throughput / records[arm]["output_tokens_per_second"] - 1)
        cells[label] = dict(concurrency=expected["concurrency"], requests=expected["requests"],
                            arms=records, orthrus_gain_pct=gains)
        if not all(record["valid"] for record in records.values()):
            invalid.append(label)

    with args.out.open("x") as report:
        json.dump(dict(fixture_sha256=reference["fixture_sha256"], slo_ms=slo, cells=cells,
                       deployments=deployments, missing_fixture_cells=missing, warmup_wave=warmup_wave), report, indent=2)
        report.write("\n")
    if invalid or missing:
        parser.exit(1, f"Invalid, unfinished or unmeasured AIPerf cells: {', '.join(invalid + missing)}\n")


if __name__ == "__main__":
    main()
