"""Prepare an isolated Orthrus runtime with the middle draft quartets skipped."""

import argparse
from pathlib import Path


def apply(path, depth):
    half = depth // 2
    skipped = 64 - depth
    text = path.read_text()
    replacements = (
        ("                       timing_suffix_only=False):",
         "                       timing_suffix_only=False, timing_spread_only=False):"),
        ("            if timing_suffix_only:\n                stop = group_layers - begin\n",
         f"            if timing_spread_only:\n                stop = {depth}\n"
         "            elif timing_suffix_only:\n                stop = group_layers - begin\n"),
        ("                layer = begin + offset\n",
         "                layer = begin + offset\n"
         "                if timing_spread_only:\n"
         f"                    if offset >= {half}:\n"
         f"                        layer = offset + {skipped}\n"),
        ("                            next_gamma = pl.slice(input_gamma, [1, 5120], [layer + 1, 0])\n",
         "                            next_layer = layer + 1\n"
         "                            if timing_spread_only:\n"
         f"                                if offset == {half - 1}:\n"
         f"                                    next_layer = {half + skipped}\n"
         "                            next_gamma = pl.slice(input_gamma, [1, 5120], [next_layer, 0])\n"),
    )
    for original, updated in replacements:
        if text.count(original) != 1:
            raise ValueError(f"Unexpected source at {original.strip()}")
        text = text.replace(original, updated)
    path.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("depth", choices=(32, 48), type=int)
    args = parser.parse_args()
    apply(args.source / "serving/orthrus/kernels/draft.py", args.depth)
