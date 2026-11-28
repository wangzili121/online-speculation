"""Export per-shape PyPTO kernel comparisons from archived validation reports."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


COLUMNS = (
    "report", "kernel", "case", "variant", "shape", "dtype", "runtime", "warmup",
    "resident_median_us", "resident_repeats", "device_window_median_us", "device_repeats",
    "native_max_abs", "torch_max_abs", "torch_relative_l2", "pair_max_abs", "bitwise", "readonly",
)


def as_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def add_profile(row, case):
    profiles = case.get("device_profiles", [])
    windows = [profile["device_task_window_us"] for profile in profiles if "device_task_window_us" in profile]
    if windows:
        row.update(device_window_median_us=median(windows), device_repeats=len(windows))


def records(path):
    report = json.loads(path.read_text())
    runtime = report.get("runtime", {})
    base = {"report": path.as_posix(), "runtime": as_json(runtime) if runtime else "",
            "warmup": report.get("measurement", {}).get("warmup_per_case", "")}
    scope = report.get("scope", "")
    if scope == "standalone_paged_draft_attention":
        settings = report.get("measurement", {})
        dtype = settings.get("dtype", "BF16 Q/K/V/gate, FP32 bias")
        for i, case in enumerate(report["cases"]):
            shape = {**report["shape"], **{key: case[key] for key in
                      ("past", "width", "cache_layer", "query_tile", "head_group", "kv_span", "score_capacity")
                      if key in case}}
            row = dict(base, kernel="paged attention", case=i, variant=case["backend"],
                       shape=as_json(shape), dtype=dtype, native_max_abs=case.get("native_max_abs"),
                       torch_max_abs=case.get("sdpa_max_abs"), pair_max_abs=case.get("pair_max_abs"),
                       bitwise=case.get("pair_bitwise", ""), readonly=case.get("inputs_byte_exact", ""))
            duration = case.get("resident_dispatch_median_seconds")
            if duration is not None:
                row.update(resident_median_us=duration * 1e6,
                           resident_repeats=len(case.get("resident_dispatch_samples_seconds", [])))
            add_profile(row, case)
            yield row
    elif scope == "standalone_head_projection_and_input_norm":
        for case in report["cases"]:
            row = dict(base, kernel=case["component"], case=case["case"], variant=case["backend"],
                       shape=as_json({"physical_rows": 32}), dtype="BF16 activation",
                       warmup=5, native_max_abs=case["native_max_abs"], torch_max_abs=case["max_abs"],
                       torch_relative_l2=case["relative_l2"], bitwise=case["native_byte_exact"],
                       readonly=case["inputs_byte_exact"], resident_median_us=case["wall_median_seconds"] * 1e6,
                       resident_repeats=len(case.get("wall_samples_seconds", [])))
            add_profile(row, case)
            yield row
    elif "physical_block_rows" in report:
        for i, case in enumerate(report["cases"]):
            shape = as_json(dict(physical_rows=report["physical_block_rows"], widths=case["widths"],
                                 value_heads=24, head_dim=128, nonzero_initial_state=True))
            for variant in ("padded", "valid", "clear"):
                key = variant + "_median_ns"
                if key in case:
                    yield dict(base, kernel="TP2-local GDN recurrence", case=i, variant=variant, shape=shape,
                               dtype="BF16 projection/output, FP32 recurrent state",
                               resident_median_us=case[key] / 1000,
                               resident_repeats=len(case[variant + "_call_ns"]),
                               torch_max_abs=case.get("CPU_max_abs") if variant == "valid" else None,
                               torch_relative_l2=case.get("CPU_relative_L2") if variant == "valid" else None,
                               bitwise=case.get("clear_bitwise" if variant == "clear" else "active_prefix_bitwise"),
                               readonly=report.get("history_bitwise_unchanged"))
    else:
        raise ValueError(f"Unrecognized kernel report: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for path in args.reports:
            writer.writerows(records(path))


if __name__ == "__main__":
    main()
