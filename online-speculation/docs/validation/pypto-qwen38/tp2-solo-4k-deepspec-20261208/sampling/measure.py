"""Measure exact full-vocabulary FP32 softmax on serving's host runtime."""

from math import isfinite
import json
from pathlib import Path
from statistics import median
from time import monotonic_ns

import torch

from serving.distributed import SamplingParams, probabilities, draw

PARAMS = SamplingParams(1)


def candidate(logits):
    low, high = torch.aminmax(logits)
    if not (isfinite(float(low)) and isfinite(float(high))):
        raise ValueError("Sampling requires finite one-dimensional CPU logits")
    return logits.float().softmax(dim=0)


def main():
    torch.set_num_threads(4)
    generator = torch.Generator().manual_seed(980406)
    cases = [torch.randn(248320, generator=generator).mul_(scale).bfloat16()
             for scale in (0.3, 1.0, 3.0, 9.0, 16.0) for _ in range(8)]
    count = 0
    for item in cases:
        a, b = probabilities(item, PARAMS), candidate(item)
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))
        ga = torch.Generator().manual_seed(980406+count)
        gb = torch.Generator().manual_seed(980406+count)
        assert draw(a,ga)==draw(b,gb) and ga.get_state().equal(gb.get_state())
        count += 1
    for invalid in (float("nan"), float("inf"), float("-inf")):
        item = cases[0].clone()
        item[16]=invalid
        for fn in (lambda x:probabilities(x,PARAMS),candidate):
            try:
                fn(item)
            except ValueError:
                pass
            else:
                raise AssertionError("Sampling accepted nonfinite logits")
    arms = [("reference", lambda x: probabilities(x,PARAMS)), ("candidate", candidate)]
    results = []
    for rows in (1,4,8):
        times={name:[] for name,_ in arms}
        for i in range(120):
            logits = cases[(i * rows) % len(cases):][:rows]
            for name, fn in (arms if i % 2 else arms[::-1]):
                start = monotonic_ns()
                for item in logits:
                    fn(item)
                if i>=20:
                    times[name].append((monotonic_ns()-start)/1e3)
        results.append({"rows":rows,"wall_median_us":{k:median(v) for k,v in times.items()},"samples_us":times})
    report={"dtype":"BF16","vocab":248320,"threads":4,"torch":torch.__version__,"exact_rows":count,"results":results}
    Path("full-vocab.json").write_text(json.dumps(report,indent=2)+"\n")
    for item in results:
        print(item["rows"],item["wall_median_us"],flush=True)


if __name__ == "__main__":
    main()
