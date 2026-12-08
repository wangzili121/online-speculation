"""Summarize one A2 chip invocation per length and arm."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def analyze(directory):
    result = {}
    for path in sorted(directory.glob("*/dfx_outputs/**/merged_swimlane*.json")):
        source = path.read_bytes()
        events = json.loads(source)["traceEvents"]
        intervals = [event for event in events if event["ph"] == "X"
                     and "kernel-duration-us" in event.get("args", {})]
        assert intervals
        epochs = {i["args"]["run_epoch"] for i in intervals}
        assert len(epochs) == 1, epochs
        kernels = Counter(row["name"].split("(")[0] for row in intervals)
        copy_events = sum(count for name, count in kernels.items() if name.startswith("orthrus_store_attention_block"))
        span = max(i["ts"] + i["dur"] for i in intervals) - min(i["ts"] for i in intervals)
        result[path.relative_to(directory).parts[0]] = dict(
            raw_sha256=hashlib.sha256(source).hexdigest(), run_epoch=next(iter(epochs)),
            device_interval_us=span, block_events=len(intervals), output_copy_block_events=copy_events,
            kernel_block_events=kernels,
        )
    return result


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2))
