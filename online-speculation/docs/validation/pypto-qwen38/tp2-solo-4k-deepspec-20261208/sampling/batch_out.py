"""Test whether batching vocabulary probabilities and random draws preserves the CPU stream."""

import json
from pathlib import Path
from statistics import median
from time import monotonic_ns

import torch


def sample_sequential(logits, generator):
    laws, tokens = [], []
    for row in logits:
        q=row.float().softmax(0)
        q=q/q.sum()
        laws.append(q)
        tokens.append(torch.multinomial(q,1,generator=generator))
    return laws, torch.cat(tokens)


def sample_batched(logits, generator):
    laws = torch.empty(logits.shape, dtype=torch.float32)
    for row, law in zip(logits, laws, strict=True):
        torch.ops.aten._softmax.out(row.float(), 0, False, out=law)
        law.div_(law.sum())
    return list(laws.unbind()), torch.multinomial(laws, 1, generator=generator).flatten()


def main():
    torch.set_num_threads(4)
    rng=torch.Generator().manual_seed(980406)
    cases=[torch.randn(4,248320,generator=rng).mul_(scale).bfloat16()
           for scale in (0.1,1.0,3.0,10.0) for _ in range(4)]
    arm=(("reference",sample_sequential),("batched",sample_batched))
    summary=[]
    for rows in (2,3,4):
        timing={name:[] for name,_ in arm}
        exact={"law":0,"tokens":0,"rng":0}
        for index in range(56):
            logits=cases[index%len(cases)][:rows]
            runs={}
            for key, method in (arm if index%2 else arm[::-1]):
                generator=torch.Generator().manual_seed(980406+index)
                start=monotonic_ns()
                law,tokens=method(logits,generator)
                elapsed=(monotonic_ns()-start)/1e3
                runs[key]=(law,tokens,generator.get_state())
                if index>=8:
                    timing[key].append(elapsed)
            a,b=runs.values()
            for k,u,v in zip(exact,a,b,strict=True):
                exact[k] += int(all(torch.equal(x,y) for x,y in zip(u,v,strict=True))
                                if k=="law" else torch.equal(u,v))
        sample=dict(rows=rows,cases=56, exact=exact,
                    wall_median_us={key:median(t) for key,t in timing.items()},samples_us=timing)
        summary.append(sample)
        print(rows,exact,sample["wall_median_us"],flush=True)
    Path("batch-out-draw.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()
