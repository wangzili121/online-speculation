"""Attribute serving phases on the host clock and inspect separate chip traces."""
import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("blueprint", type=Path)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("blueprint_trace_tools", args.blueprint / "scripts/trace_tools.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results = {}
    for path in sorted(args.capture.glob("trace-c*-i*-v*.json")):
        manifest = dict(
            identity={"capture": path.name, "model": "Qwen3.8-27B", "tp":2, "k":16},
            target_clock_domain="host_monotonic",
            sources=[dict(path=path.name, clock_domain="host_monotonic", format="chrome")],
        )
        manifest_path = args.capture / "capture-manifest.json"
        manifest_path.write_text(json.dumps(manifest))
        trace = module.merge(manifest_path)
        summary = module.analyze(trace, ["request", "scheduler", "worker", "runtime"])
        phases = defaultdict(list)
        for row in trace["traceEvents"]:
            if row["name"] == "runtime.batch" and row["ph"] == "X":
                phase_set = set(row["args"]["phases"])
                phase = next(iter(phase_set)) if len(phase_set) == 1 else "mixed"
                phases[phase].append(row["dur"])
        summary["host_runtime_by_phase"] = {
            phase: dict(calls=len(times), median_ms=median(times) / 1000, total_ms=sum(times) / 1000)
            for phase, times in phases.items()
        }
        results[path.name] = summary
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
