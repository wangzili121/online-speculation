"""Collect compute-only spans in the exact launch order from the resident benchmark."""

from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median


report = json.loads(Path("gqa-scan-results.json").read_text())
spans = [(int(inv), int(duration) / 1000, handle) for inv, handle, duration in re.findall(
    r"inv=(\d+) hid=(\w+) depth=\d+ name=chip\.run\.runner_run\.device_wall\.sched ts=\d+ dur=(\d+)",
    Path("device-scheduler.spans").read_text(),
)]
spans.sort()
assert [inv for inv, _, _ in spans] == list(range(1, len(spans) + 1))
index = 0
cases = []
for case in report["cases"]:
    modes = tuple(case["wall_samples_us"])
    num_trials = len(case["wall_samples_us"][modes[0]]) + 5
    samples = defaultdict(list)
    handles = defaultdict(set)
    for trial in range(num_trials):
        for mode in modes:
            _, duration, handle = spans[index]
            index += 1
            handles[mode].add(handle)
            if trial >= 5:
                samples[mode].append(duration)
    assert all(len(handle) == 1 for handle in handles.values())
    assert len(set.union(*handles.values())) == len(modes)
    cases.append(dict(batch=case["batch"], scenario=case["scenario"],
                      medians_us={mode: median(times) for mode, times in samples.items()},
                      samples_us=samples))
assert index == len(spans)
Path("device-scheduler-times.json").write_text(json.dumps(cases, indent=2) + "\n")
for case in cases:
    print(case["batch"], case["scenario"], case["medians_us"])
