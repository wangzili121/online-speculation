"""Bound host-only savings and report the matched MTP3 gap without mixing card pairs."""

import argparse
import ast
import json
from math import prod
from pathlib import Path


def records(path, pattern):
    report = json.loads(path.read_text())
    if not report["complete"]:
        raise ValueError(f"Incomplete benchmark {path}")
    return report["identity"], {
        row["concurrency"]: row for row in report["samples"] if row["pattern"] == pattern
    }


def weight_payload(source):
    module = ast.parse(source.read_text())
    banks = next(ast.literal_eval(node.value) for node in module.body
                 if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == "TP_BANK_SPECS"
                         for target in node.targets))
    params = {name: prod(shape) * {"float32": 4, "bfloat16": 2}[dtype]
              for name, shape, dtype in banks}
    return {
        "ffn": params["mlp_gate_up"] + params["mlp_down"],
        "attention": sum(v for k, v in params.items() if k.startswith(("delta_", "full_"))),
        "vocabulary_projection": params["lm_head"],
        "mtp_additional_parameters": sum(v for k, v in params.items() if k.startswith("mtp_")),
    }


def target_totals(row):
    totals = {}
    for shape in row["target_shapes"]:
        if shape.get("path", shape.get("kind")) == "verify":
            route = "verify"
        elif shape.get("prefill_requests", shape.get("prefill")):
            route = "mixed" if shape.get("decode_requests", shape.get("decode")) else "prefill"
        else:
            route = "ordinary_decode"
        result = totals.setdefault(route, {"count": 0, "worker_ns": 0, "host_ns": 0})
        result["count"] += shape["calls"]
        result["worker_ns"] += shape["worker_ns"]
        result["host_ns"] += shape["total_ns"] - shape["worker_ns"]
    return totals


def compare_matrix(directory):
    base, mtp = records(directory / "mtp3-phase-profile.json", "baseline")
    candidate, orth = records(directory / "orthrus-phase-profile.json", "near")
    if {k: v for k, v in base.items() if k != "source"} != {
        k: v for k, v in candidate.items() if k != "source"
    }:
        raise ValueError("MTP3 and Orthrus workload or device identity differs")
    result = []
    for width, row in orth.items():
        ref = mtp[width]
        if row["first_difference"] is not None or ref["first_difference"] is not None:
            raise ValueError(f"AR parity failed at concurrency {width}")
        if (row["requests"], row["output_limit"]) != (ref["requests"], ref["output_limit"]):
            raise ValueError(f"Output count differs at concurrency {width}")
        gap_ns = round(1e9 * (row["seconds"] - ref["seconds"]))
        target = target_totals(row)
        result.append({
            "concurrency": width,
            "accepted": row["accepted_per_round"],
            "mtp_tok_s": ref["tok_s"],
            "orthrus_tok_s": row["tok_s"],
            "gap_ns": gap_ns,
            "target_phases": target,
            "maximum_target_host_savings_ns": sum(p["host_ns"] for p in target.values()),
            "maximum_external_restore_savings_ns": row["stats"]["restore_ns"],
        })
    return {"identity": base, "samples": result}


def compare_packing(path):
    report = json.loads(path.read_text())
    if not report["complete"] or not report["mixed_tokens_and_rng_exact"]:
        raise ValueError("Incomplete packing validation")
    patterns = sorted({(r["concurrency"], r["pattern"]) for r in report["samples"]})
    result = []
    for width, pattern in patterns:
        rows = {r["arm"]: r for r in report["samples"]
                if r["concurrency"] == width and r["pattern"] == pattern}
        item = {"concurrency": width, "pattern": pattern}
        for arm in ("reference", "packed"):
            row = rows[arm]
            if row["first_difference"] is not None:
                raise ValueError(f"AR parity failed at {width}/{pattern}/{arm}")
            item[arm] = {
                "tok_s": row["tok_s"], "accepted": row["accepted_per_round"],
                "wall_ns": round(row["seconds"] * 1e9),
                "target_phases": target_totals(row),
                "draft_handoff": row["draft_handoff"],
            }
        result.append(item)
    return {"identity": report["identity"], "mixed_tokens_and_rng_exact": True, "samples": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--packing", type=Path)
    options = parser.parse_args()
    result = {"matched_matrix": compare_matrix(options.matrix),
              "rank_local_checkpoint_bytes": weight_payload(options.weights)}
    if options.packing:
        result["packing_comparison"] = compare_packing(options.packing)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
