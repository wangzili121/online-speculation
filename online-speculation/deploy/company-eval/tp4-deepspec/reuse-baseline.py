"""Import completed DeepSpec baseline cells from a previous plan."""

import argparse
import json
import math
import sys
from pathlib import Path

from bench import matched_rows, parse_concurrency, result_header
from prepare import CONTEXT, DATASETS, OUTPUT, REVISION, digest, write_json


def stage_dirs(root, stage):
    status = root / "status.tsv"
    candidates = [root / stage]
    if status.is_file():
        for line in status.read_text().splitlines():
            fields = line.split("\t")
            if len(fields) == 3 and fields[0] == stage:
                path = Path(fields[2]).resolve()
                if path.parent == root:
                    candidates.append(path)
    return list(dict.fromkeys(reversed(candidates)))


def read_cell(path, rows, expected):
    raw = path.read_bytes()
    cell = json.loads(raw)
    for key, value in expected.items():
        if cell["provenance"].get(key) != value:
            raise ValueError(f"{path}: incompatible {key}")
    records, summary = cell["requests"], cell["summary"]
    if [item["id"] for item in records] != [row["id"] for row in rows]:
        raise ValueError(f"{path}: incompatible request IDs or order")
    for row, item in zip(rows, records, strict=True):
        length = item["completion_tokens"]
        if (item["prompt_tokens"] != len(row["tokens"]) or type(length) is not int
                or not 1 <= length <= OUTPUT
                or item["finish"] not in ("length", "stop")
                or ("fixed_output_tokens" in row and length != row["fixed_output_tokens"])):
            raise ValueError(f"{path}: invalid token counts or finish state for {row['id']}")
    if (summary["requests"] != len(records)
            or summary["output_tokens"] != sum(item["completion_tokens"] for item in records)
            or any(not math.isfinite(summary[key]) or summary[key] <= 0 for key in ("wall_s", "tok_s"))):
        raise ValueError(f"{path}: invalid throughput summary")
    return raw


def collect(source, args, workloads, header):
    fixed = args.length_reference is not None
    if digest((source / "fixture.json").read_bytes()) != header["fixture_sha256"]:
        raise ValueError(f"{source}: fixture differs from the current run")
    cells = {}
    for dataset, (rows, ref_hash) in workloads.items():
        for concurrency in args.concurrency:
            expected = dict(dataset=dataset, concurrency=concurrency, length_reference_sha256=ref_hash, **header)
            path = Path("mtp3") / dataset / f"c{concurrency}.json"
            cells[path] = read_cell(source / path, rows, dict(arm="mtp3", launch=args.mtp_launch, **expected))
            ar_path = Path("ar") / dataset / f"c{concurrency}.json"
            if not fixed and (concurrency == 1 or (source / ar_path).is_file()):
                cells[ar_path] = read_cell(source / ar_path, rows, dict(arm="ar", **expected))
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_plan", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--cards", required=True)
    parser.add_argument("--concurrency", required=True, type=parse_concurrency)
    parser.add_argument("--mtp-launch", required=True)
    parser.add_argument("--length-reference", type=Path)
    args = parser.parse_args()

    source_root = args.previous_plan.resolve()
    if source_root in (args.output.resolve(), *args.output.resolve().parents):
        parser.error("Use a new run directory outside the previous plan")
    data = args.fixture.read_bytes()
    fixture = json.loads(data)
    if (fixture["revision"], fixture["context"], fixture["max_tokens"]) != (REVISION, CONTEXT, OUTPUT):
        parser.error("Expected the pinned DeepSpec fixture")
    fixed = args.length_reference is not None
    if not fixed and 1 not in args.concurrency:
        parser.error("Natural reuse requires C1 historical AR for the length reference")
    header = result_header(data, fixture, False, args.cards, fixed)
    workloads = {dataset: (fixture["rows"][dataset], None) for dataset in DATASETS}
    if fixed:
        workloads = {
            dataset: matched_rows(args.length_reference, rows, dataset, header["fixture_sha256"],
                                  fixture["model_files"], args.cards)
            for dataset, (rows, _) in workloads.items()
        }
    stage = "deepspec-matched-full" if fixed else "deepspec-short-full"
    errors = []
    for source in stage_dirs(source_root, stage):
        try:
            cells = collect(source, args, workloads, header)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(str(exc))
            continue
        for path, raw in cells.items():
            dest = args.output / path
            if dest.exists() and dest.read_bytes() != raw:
                parser.error(f"Existing results conflict with historical baseline at {dest}")
        for path, raw in cells.items():
            dest = args.output / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                temporary = dest.with_suffix(".pending")
                temporary.write_bytes(raw)
                temporary.replace(dest)
        write_json(args.output / "baseline-reuse.json",
                   dict(source=str(source), mtp3="reused", ar="historical" if not fixed else "omitted",
                        files={str(path): digest(raw) for path, raw in cells.items()}))
        print(f"Reused DeepSpec baselines from {source}", file=sys.stderr)
        print("reuse")
        return

    errors_text = "\n".join(errors)
    if not fixed:
        parser.error(f"Natural AR/MTP3 baseline incomplete or incompatible.\n{errors_text}")
    print(f"No compatible complete matched MTP3 baseline. Running matched MTP3.\n{errors_text}", file=sys.stderr)
    write_json(args.output / "baseline-reuse.json",
               dict(source=None, length_reference=str(args.length_reference), mtp3="fresh", ar="omitted"))
    print("run-mtp3")


if __name__ == "__main__":
    main()
