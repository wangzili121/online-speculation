"""Export per-shape PyPTO kernel comparisons from archived validation reports."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


COLUMNS = (
    "report", "kernel", "case", "variant", "shape", "dtype", "runtime", "warmup",
    "resident_median_us", "resident_repeats", "device_window_median_us", "device_repeats",
    "native_max_abs", "torch_max_abs", "torch_relative_l2", "state_max_abs", "pair_max_abs", "bitwise", "readonly",
    "status", "error",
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
    if not report.get("passed", True) and not report.get("cases"):
        settings = report.get("shape", {key: report[key] for key in ("value_tile", "inputs") if key in report})
        yield dict(base, kernel=scope, variant=path.stem, shape=as_json(settings), status="failed",
                   error=report.get("error", ""))
        return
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
    elif scope in ("standalone_head_projection_and_input_norm", "gdn_auxiliary_only"):
        for case in report["cases"]:
            error = case["max_abs"]
            if isinstance(error, list):
                error = max(error)
            row = dict(base, kernel=case["component"], case=case["case"], variant=case["backend"],
                       shape=as_json({"physical_rows": 32}), dtype="BF16 activation",
                       warmup=5 if scope == "standalone_head_projection_and_input_norm" else "",
                       native_max_abs=case.get("native_max_abs"), torch_max_abs=error,
                       torch_relative_l2=case.get("relative_l2"), bitwise=case.get("native_byte_exact"),
                       readonly=case["inputs_byte_exact"], resident_median_us=case["wall_median_seconds"] * 1e6,
                       resident_repeats=len(case.get("wall_samples_seconds", [])))
            add_profile(row, case)
            yield row
    elif scope == "gdn_recurrence_only":
        for i, case in enumerate(report["cases"]):
            shape = dict(physical_rows=32, heads=48, head_dim=128, value_tile=report["value_tile"],
                         width=case["width"], nonzero_history=case["nonzero_history"],
                         input_layout=report.get("inputs", ""))
            row = dict(base, kernel="GDN recurrence", case=i, variant=case["backend"], shape=as_json(shape),
                       dtype="BF16 output, FP32 state", torch_max_abs=case["output_max_abs"],
                       state_max_abs=case["state_max_abs"], readonly=case.get("inputs_byte_exact"),
                       resident_median_us=case["resident_dispatch_median_seconds"] * 1e6,
                       resident_repeats=len(case.get("resident_dispatch_samples_seconds", [])))
            add_profile(row, case)
            yield row
    elif "physical_block_rows" in report:
        for i, case in enumerate(report["cases"]):
            shape = dict(physical_rows=report["physical_block_rows"], widths=case["widths"],
                         value_heads=24, head_dim=128, nonzero_initial_state=True)
            for variant in ("padded", "valid", "clear", "tile32"):
                key = variant + "_median_ns"
                if key in case:
                    config = as_json({**shape, "value_tile": 32 if variant == "tile32" else 64})
                    bitwise_key = f"{variant}_bitwise" if variant not in ("padded", "valid") else "active_prefix_bitwise"
                    row = dict(base, kernel="TP2-local GDN recurrence", case=i, variant=variant, shape=config,
                               dtype="BF16 projection/output, FP32 recurrent state", warmup=report.get("warmup_per_case", ""),
                               resident_median_us=case[key] / 1000, resident_repeats=len(case[variant + "_call_ns"]),
                               torch_max_abs=case.get("CPU_max_abs") if variant == "valid" else None,
                               torch_relative_l2=case.get("CPU_relative_L2") if variant == "valid" else None,
                               bitwise=case.get(bitwise_key), readonly=report.get("history_bitwise_unchanged"))
                    windows = case.get("device_windows_us", {}).get(variant, [])
                    if windows:
                        row.update(device_window_median_us=median(windows), device_repeats=len(windows))
                    yield row
    elif scope == "resident TP2-local GDN prefix restore":
        for i, case in enumerate(report["cases"]):
            shape = {**report["shapes"], "controls": case["controls"], "entry_count": case["entry_count"]}
            for variant, wall in case["resident_median_us"].items():
                tile = report.get("state_tiles", {}).get(variant, 64 if variant == "candidate" else None)
                variant_shape = as_json({**shape, "state_tile": tile})
                yield dict(base, kernel="TP2-local GDN prefix restore", case=i, variant=variant, shape=variant_shape,
                           dtype=as_json(report["dtypes"]), warmup=report["warmup"],
                           resident_median_us=wall, resident_repeats=report["repeats"],
                           device_window_median_us=case["device_median_us"][variant],
                           device_repeats=report["profile_repeats"], bitwise=case["restored_bitwise"],
                           readonly=case["snapshot_and_unrelated_slot_bitwise"])
    elif scope == "native convolution write audit":
        for i, case in enumerate(report["cases"]):
            shape = as_json(dict(state_shape=report["state_shape"], physical_rows=report["physical_rows"],
                                 logical_slots=report["logical_slots"], lengths=case["lengths"]))
            for variant, wall in case["resident_median_us"].items():
                yield dict(base, kernel="validation convolution snapshots", case=i, variant=f"mode{variant}",
                           shape=shape, dtype="BF16", warmup=report["warmup"], resident_median_us=wall,
                           resident_repeats=report["repeats"], bitwise=case["output_and_state_bitwise_equal"],
                           status="snapshot write mask checked" if case["exact_written_and_unwritten_snapshot_rows"] else "")
    elif scope == "single NPU with TP2-local Qwen3.8 draft projections":
        for name, case in report["cases"].items():
            for rows in case["compute_rows"]:
                r = str(rows)
                shape = as_json(dict(compute_rows=rows, input_channels=case["input_channels"],
                                     output_channels=case["output_channels"],
                                     precision_checked_rows=case["precision_checked_rows"]))
                yield dict(base, kernel=name, variant=f"M{rows}", shape=shape,
                           dtype=f'{case["input_dtype"]} → {case["output_dtype"]}', warmup=report["warmup"],
                           resident_median_us=case["resident_median_us"][r], resident_repeats=report["repeats"],
                           device_window_median_us=case["device_window_median_us"][r],
                           device_repeats=report["profile_repeats"], torch_max_abs=case["torch_max_abs"][r],
                           pair_max_abs=case["pair_max_abs"], bitwise=case["pair_max_abs"] == 0,
                           readonly=case["weights_bitwise_unchanged"])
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
