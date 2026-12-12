"""Freeze Blueprint fixed-length workloads for the TP4 AIPerf comparison."""

import argparse
from pathlib import Path
import random

from prepare import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=("short", "long"), required=True)
    parser.add_argument("--concurrency", default="1,2,4,8")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    concurrency = tuple(map(int, args.concurrency.split(",")))
    if not concurrency or len(set(concurrency)) != len(concurrency) or any(c < 1 or c > 32 for c in concurrency):
        parser.error("Choose distinct client concurrencies in [1, 32]")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    corpus = tokenizer.encode(
        "def accumulate(values):\n    total = 0\n    for value in values:\n        total += value\n"
        "    return total\n# Write a test for an empty list and a list of integers.\n",
        add_special_tokens=False,
    )
    if len(corpus) < 8:
        raise ValueError("Tokenizer produced too few corpus tokens")
    context = 4096 if args.profile == "short" else 262144
    lengths = (128, 256, 512, 1024) if args.profile == "short" else (8192, 32768)
    if args.smoke:
        lengths = (lengths[0],)
    cells = []
    for length in lengths:
        for active in concurrency:
            # Run the Blueprint short C1/C4 scans and two narrower cross-concurrency sweeps.
            if not args.smoke and args.profile == "short" and (
                (active == 4 and length == 128) or (active not in (1, 4) and length < 512)
            ):
                continue
            output = 24 if args.smoke else (64 if active == 1 else 128) if context == 4096 else 1024
            count = active if args.smoke else max(4, 2 * active)
            label = f"isl{length}-osl{output}-c{active}"
            rng = random.Random(20110001 + length)
            prompts = []
            for _ in range(count):
                ids = rng.sample(corpus, 8)
                ids.extend((corpus * (1 + length // len(corpus)))[:length - len(ids)])
                prompts.append(ids)
            if len({tuple(ids) for ids in prompts}) != count:
                raise RuntimeError(f"Duplicate synthetic inputs in {label}")
            cells.append(dict(label=label, concurrency=active, output=output, prompts=prompts))
    write_json(args.out, dict(context=context, output=2048, ignore_eos=True, temperature=0,
                               blueprint_commit="5d28dc7", profile=args.profile, cells=cells))


if __name__ == "__main__":
    main()
