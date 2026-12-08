"""Measure unchanged CPU sampling under different host thread counts."""

import json
from pathlib import Path
from statistics import median
from time import monotonic_ns

import numpy
import torch

from cdf_draw import inverse_cdf
from serving.distributed import SamplingParams
from serving.orthrus.verification import proposal_probabilities

def numpy_cdf(probs, rng):
    cdf = numpy.cumsum(probs.numpy(), dtype=numpy.float64)
    total = cdf[-1]
    value = min(float(torch.rand((), dtype=torch.float64, generator=rng)) * total,
                numpy.nextafter(total, 0.0))
    return int(numpy.searchsorted(cdf, value, side="right"))

def main():
    rng = torch.Generator().manual_seed(980406)
    params = SamplingParams(temperature=1)
    logits = [(torch.randn(248320, generator=rng) * scale).bfloat16()
              for scale in (1., 4., 8., 12.) for _ in range(8)]
    baseline = [proposal_probabilities(row, params) for row in logits]
    functions = {
        "probabilities": lambda i: proposal_probabilities(logits[i], params),
        "torch_draw": lambda i: int(torch.multinomial(baseline[i], 1, generator=rng)),
        "torch_cdf": lambda i: inverse_cdf(baseline[i], rng),
        "numpy_cdf": lambda i: numpy_cdf(baseline[i], rng),
    }
    report = {}
    for threads in (4, 1, 2, 8):
        torch.set_num_threads(threads)
        assert all(torch.equal(functions["probabilities"](i), p) for i,p in enumerate(baseline))
        a = torch.Generator().manual_seed(49732)
        b = torch.Generator().manual_seed(49732)
        assert all(inverse_cdf(baseline[i % len(logits)], a) == numpy_cdf(baseline[i % len(logits)], b)
                   for i in range(256))
        samples = {label: [] for label in functions}
        for i in range(112):
            row = i % len(logits)
            for label, fn in (list(functions.items()) if i % 2 else list(functions.items())[::-1]):
                start = monotonic_ns()
                fn(row)
                elapsed = (monotonic_ns() - start) / 1e3
                if i >= 16:
                    samples[label].append(elapsed)
        report[threads] = {
            "median_us": {label: median(s) for label, s in samples.items()},
            "raw_us": samples,
        }
    print({threads: res["median_us"] for threads, res in report.items()})
    Path("thread-sweep.json").write_text(json.dumps(report, indent=2) + "\n")

if __name__ == "__main__":
    main()
