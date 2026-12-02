"""Group the longest actual A2 dispatch per rank using PyPTO kernel names."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re


STAGES = {
    "ar": {"ar-target": "model_fwd"},
    "mtp3": {"mtp3-fused-target": "model_fwd"},
    "orth8": {"orth8-target": "model_fwd", "orth8-draft": "predict"},
}
FUNCTION_ID = re.compile(r"FuncId:(\d+)")
SYMBOL = re.compile(r'"func_id":\s*(\d+),\s*"name":\s*"([^"]+)"')
GENERIC = re.compile(r"^func_\d+")
CATEGORIES = [
    ("collective", r"(?:^|_)tp(?:_|[0-9])|allreduce|reduce_scatter|all_gather"),
    ("ffn", r"mlp|ffn|swiglu|gate_up"),
    ("lm_output", r"greedy|argmax|top[1k]|logit_input|lm_head"),
    ("attention", r"paged|gqa|lsev|attention|rope|softmax"),
    ("projection", r"projection|linear|matmul|decode_fixpipe"),
    ("gdn", r"gdn|delta|recurrent|conv"),
    ("norm", r"norm|residual"),
]


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            digest.update(data)
    return digest.hexdigest()


def category(name):
    return next((key for key, exp in CATEGORIES if re.search(exp, name, re.I)), "other")


def names_for_raw(entry, raw_size, program, sources):
    same = [path for path in sources[raw_size] if file_sha256(path) == entry["sha256"]]
    configs = {path.parents[3] / "next_levels" / program / "kernel_config.py" for path in same}
    if not configs:
        return {}
    normalized = [dict((int(i), name) for i, name in SYMBOL.findall(path.read_text())) for path in configs]
    assert all(item == normalized[0] for item in normalized), (entry["path"], sorted(configs))
    return normalized[0]


def measure(entry, program, sources, target_symbols):
    raw = Path("device-profiles") / entry["path"]
    assert file_sha256(raw) == entry["sha256"]
    value = json.loads(raw.read_text())
    intervals = defaultdict(lambda: defaultdict(int))
    by_name = defaultdict(float)
    mapping = None
    for event in value["traceEvents"]:
        if event.get("cat") != "event" or event.get("ph") != "X" or event["dur"] <= 0:
            continue
        name = event["name"].split("(", 1)[0]
        if GENERIC.match(name):
            if mapping is None:
                mapping = names_for_raw(entry, raw.stat().st_size, program, sources) or target_symbols
            m = FUNCTION_ID.search(event["args"]["event-hint"])
            assert m and int(m[1]) in mapping, (entry["path"], name, len(mapping or ()))
            name = mapping[int(m[1])]
        kind = category(name)
        start, duration = event["ts"], event["dur"]
        intervals[start][kind] += 1
        intervals[start + duration][kind] -= 1
        by_name[name] += duration
    last = min(intervals)
    active = defaultdict(int)
    result = defaultdict(float)
    for at in sorted(intervals):
        keys = [key for key, count in sorted(active.items()) if count]
        result["+".join(keys) if keys else "idle"] += at - last
        for key, delta in intervals[at].items():
            active[key] += delta
            assert active[key] >= 0
        last = at
    assert not any(active.values())
    total = last - min(intervals)
    assert abs(total - entry["window_us"]) < 0.02
    return dict(trace=entry["path"], sha256=entry["sha256"], program=program, duration_us=round(total, 2),
                intervals_us={key:round(us,2) for key,us in result.items() if us},
                named_kernels=len(by_name), numeric_names_resolved=bool(mapping))


def main():
    sources = defaultdict(list)
    for path in Path("build_output").glob("*/dfx_outputs/rank*/d*/merged_swimlane*.json"):
        sources[path.stat().st_size].append(path)
    report = {}
    for phase, roles in STAGES.items():
        value = json.loads(Path(f"{phase}-trace.json").read_text())
        assert value["complete"] and value["profile_dispatch_exact"]
        phase_report = {"cards": value["cards"], "tp": value["tp"], "release": value["release"],
                        "input_len": value["input_len"], "context": value["context"], "batches": {}}
        for batch, row in value["batches"].items():
            outputs = {}
            for label, program in roles.items():
                tiny_and_primary = row["traces"][label]["traces"]
                by_rank_size = len(tiny_and_primary) // 2
                assert by_rank_size * 2 == len(tiny_and_primary)
                dispatches = [
                    max(tiny_and_primary[i:i+by_rank_size], key=lambda row: row["window_us"])
                    for i in (0, by_rank_size)
                ]
                # A target phase compiles one model_fwd entry for both dynamic
                # batch sizes. The retained B2 source can resolve B1 names when
                # the profiler's reused output directory discarded the B1 copy.
                target_symbols = {}
                if program == "model_fwd":
                    for captured in value["batches"]["2"]["traces"][label]["traces"]:
                        if captured["window_us"] < 3000:
                            continue
                        size = (Path("device-profiles") / captured["path"]).stat().st_size
                        target_symbols = names_for_raw(captured, size, program, sources)
                        if target_symbols:
                            break
                outputs[label] = dict(rows=row["traces"][label]["query_rows"],
                                      main_dispatches=[measure(d, program, sources, target_symbols) for d in dispatches])
            phase_report["batches"][batch] = outputs
        report[phase] = phase_report
    Path("primary-window-attribution.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
