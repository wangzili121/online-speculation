"""Check exact CPU single-sample Torch RNG and compare the exponential race."""

import json
from pathlib import Path
from statistics import median
from time import monotonic_ns

import torch

from serving.distributed import draw


def race(probs, generator):
    scratch = torch.empty_like(probs).exponential_(1.0, generator=generator)
    torch.div(probs, scratch, out=scratch)
    return int(scratch.argmax())


def main():
    torch.set_num_threads(4)
    rng = torch.Generator().manual_seed(4184)
    distributions = []
    for scale in (0.01, 1.0, 6.0, 15.0):
        for _ in range(16):
            values = torch.randn(248320, generator=rng).mul_(scale)
            distributions.append(values.softmax(dim=0))
    for _ in range(4):
        values = torch.rand(248320, generator=rng)
        values[values<0.999] = 0
        distributions.append(values / values.sum())
    exact = 0
    pair = (("reference",draw),("race",race))
    samples={name:[] for name,_ in pair}
    for trial in range(136):
        p = distributions[trial % len(distributions)]
        outcomes = {}
        seed = 980406 + trial
        for name, method in (pair if trial % 2 else pair[::-1]):
            generator=torch.Generator().manual_seed(seed)
            start=monotonic_ns()
            output=method(p,generator)
            elapsed=(monotonic_ns()-start)/1e3
            outcomes[name]=(output,generator.get_state())
            if trial>=12:
                samples[name].append(elapsed)
        a,b=outcomes.values()
        assert a[0]==b[0] and torch.equal(a[1],b[1]),trial
        exact += 1
    report={"vocab":248320, "threads":4, "torch":torch.__version__, "exact":exact,
            "median_us":{key:median(x) for key,x in samples.items()}, "raw_us":samples}
    Path("draw-race.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["median_us"],exact)


if __name__ == "__main__":
    main()
