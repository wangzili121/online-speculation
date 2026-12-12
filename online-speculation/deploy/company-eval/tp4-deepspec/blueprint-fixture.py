"""Freeze Blueprint fixed-length workloads for the TP4 AIPerf comparison."""

import argparse
from pathlib import Path
import random

from prepare import write_json


def profile_cases(profile, concurrency, smoke):
    if smoke:
        return [(128, 24, active, 0) for active in concurrency]
    if profile == "short":
        return [
            (length, 64 if active == 1 else 128, active, 0)
            for length in (128, 256, 512, 1024)
            for active in concurrency
            if (active == 1 or (active == 4 and length >= 256) or length >= 512)
        ]
    if profile == "long":
        return [(length, 1024, active, 0)
                for length in (8192, 32768) for active in concurrency]
    if profile == "cold":
        return [(131072, 1, active, 0) for active in concurrency]
    if profile == "warm":
        return [(prefix + delta, 256, active, prefix)
                for prefix, delta in ((65536, 1024), (258048, 2048))
                for active in concurrency]
    return [(length, output, active, 0)
            for length in (32768, 131072) for output in (128, 4096)
            for active in concurrency]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=("short", "long", "cold", "warm", "decode"), required=True)
    parser.add_argument("--concurrency", default="1,2,4,8")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    concurrency = tuple(map(int, args.concurrency.split(",")))
    if not concurrency or len(set(concurrency)) != len(concurrency) or any(c < 1 or c > 8 for c in concurrency):
        parser.error("Choose distinct client concurrencies in [1, 8]")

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
    cells = []
    for length, output, active, prefix_length in profile_cases(args.profile, concurrency, args.smoke):
        count = active if args.smoke else max(4, 2 * active)
        label = f"isl{length}-osl{output}-c{active}"
        rng = random.Random(20110001 + length + (active * context if prefix_length else 0))

        def tokens(size):
            ids = rng.sample(corpus, 8)
            ids.extend((corpus * (1 + size // len(corpus)))[:size - len(ids)])
            return ids

        prefix = tokens(prefix_length) if prefix_length else []
        prompts = [prefix + tokens(length - prefix_length) for _ in range(count)]
        if len({tuple(ids[:8] if not prefix else ids[prefix_length:prefix_length + 8])
                for ids in prompts}) != count:
            raise ValueError(f"Duplicate synthetic inputs in {label}")
        cell = dict(label=label, concurrency=active, output=output, prompts=prompts)
        if prefix:
            cell.update(prefix_tokens=prefix_length, warmup_prompt=prefix)
        cells.append(cell)
    write_json(args.out, dict(context=context, output=2048, ignore_eos=True, temperature=0,
                               blueprint_commit="5d28dc7", profile=args.profile, cells=cells))



if __name__ == "__main__":
    main()
