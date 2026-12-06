import ast
import json
from pathlib import Path
import re
from statistics import median
import sys

text = Path(sys.argv[1]).read_text()
cases = []
for line in text.splitlines():
    match = re.match(r"^(1|8|32) ([0-3]) (\{.*?\}) (\{.*?\}) (\{.*?\})$", line)
    if match:
        batch, scenario = map(int, match.groups()[:2])
        bits, nonfinite, wall = [ast.literal_eval(x) for x in match.groups()[2:]]
        cases.append(dict(batch=batch, scenario=scenario, different_bits=bits,
                          nonfinite=nonfinite, wall_medians_us=wall))
records = [(int(inv), int(dur) / 1e3) for inv,dur in re.findall(
    r"inv=(\d+) hid=\w+ depth=\d+ name=chip\.run\.runner_run\.device_wall\.sched ts=\d+ dur=(\d+)", text)]
assert sorted(n for n,_ in records) == list(range(1, len(records) + 1))
assert cases and len(records) >= len(cases) * 26
for i, case in enumerate(cases):
    rows = records[i * 26 + 6:(i + 1) * 26]
    names = tuple(case["wall_medians_us"])
    assert len(names)==2
    case["device_medians_us"] = {n: median(x[1] for x in rows[j::2]) for j,n in enumerate(names)}
    case["device_samples_us"] = {n: [x[1] for x in rows[j::2]] for j,n in enumerate(names)}
Path(sys.argv[2]).write_text(json.dumps(cases, indent=2) + "\n")
for case in cases:
    print(case["batch"],case["scenario"],case["different_bits"],case["device_medians_us"])
