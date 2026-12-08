"""Characterize inverse-CDF categorical sampling on the serving host."""

import json
from pathlib import Path
from statistics import median
from time import monotonic_ns

import torch


def inverse_cdf(probs, generator):
    cdf = probs.cumsum(dim=0, dtype=torch.float64)
    total = cdf[-1]
    value = torch.rand((), dtype=torch.float64, generator=generator) * total
    value = torch.minimum(value, torch.nextafter(total, total.new_zeros(())))
    return int(torch.searchsorted(cdf, value, right=True))


def main():
    torch.set_num_threads(4)
    rng = torch.Generator().manual_seed(980406)
    tests = []
    for scale in (.3, 1., 4., 12.):
        density = torch.randn(248320, generator=rng).mul_(scale).softmax(0)
        tests.append(density)
    sparse = torch.zeros(248320)
    sparse[[0, 4096, 124159, -1]] = torch.tensor([0.04, 0.36, 0.49, 0.11])
    tests.append(sparse)
    audit = []
    for p in tests:
        cdf = p.cumsum(0, dtype=torch.float64)
        assert (cdf[-1]>0).item()
        n = 120000
        draws = torch.rand(n, dtype=torch.float64, generator=rng) * cdf[-1]
        ids = torch.searchsorted(cdf, draws, right=True)
        assert bool(torch.all(p[ids] > 0))
        groups = torch.arange(0, 9, dtype=torch.int64) * (len(p)//8)
        expected = torch.diff(torch.cat((cdf.new_zeros(1), cdf[groups[1:]-1]))) / cdf[-1]
        observed = torch.bincount(ids // (len(p)//8), minlength=8).double() / n
        standard = torch.sqrt(expected * (1-expected)/n)
        assert torch.all((observed-expected).abs() <= 6*standard + 2/n)
        audit.append(dict(expected=expected.tolist(), observed=observed.tolist()))
    functions = (("reference", lambda p,g:int(torch.multinomial(p,1,generator=g))),
                 ("inverse_cdf", inverse_cdf))
    perf = {label:[] for label,_ in functions}
    for i in range(110):
        p = tests[i % len(tests)]
        for label, fn in functions if i%2 else functions[::-1]:
            start=monotonic_ns()
            token=fn(p,rng)
            elapsed=(monotonic_ns()-start)/1e3
            assert p[token]>0
            if i>=10:
                perf[label].append(elapsed)
    data = dict(vocab=248320, dtype="fp32", threads=4, samples_per_audit=120000,
                median_us={label:median(times) for label,times in perf.items()}, raw_us=perf, audit=audit)
    Path("inverse-cdf.json").write_text(json.dumps(data,indent=2)+"\n")
    print(data["median_us"])


if __name__ == "__main__":
    main()
