#!/usr/bin/env python3
"""Compare materialized and view-based Verify hidden-state staging."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from models.deepseek_v4_1_flash_a3.config import FLASH
from models.deepseek_v4_1_flash_a3.host import prepare_prefill_inputs
from models.deepseek_v4_1_flash_a3.replay import DecodeInputs
from models.deepseek_v4_1_flash_a3.utils import prepare_decode_inputs


def measure(rounds, warmup):
    results = []
    rng = torch.Generator().manual_seed(62269)
    hidden = FLASH.hidden_size
    for context in (512, 8192, 16384):
        template = prepare_prefill_inputs(torch.empty(0, hidden, dtype=torch.bfloat16), 16,
                                          max_seq_len=context, request_slots=2)
        all_fields = prepare_decode_inputs(template)
        staging = DecodeInputs({name: value for name, value in all_fields.items()
                                if name not in ("freqs_cos", "freqs_sin")})
        for active_dps in (1, 2, 4):
            for tokens in (1, 7, 16):
                cases = []
                for _ in range(active_dps):
                    embedding = torch.zeros((16, hidden), dtype=torch.bfloat16)
                    embedding[:tokens] = torch.randn((tokens, hidden), generator=rng).bfloat16()
                    cases.append(dict(template, embedding=embedding))
                names = ("baseline", "current")
                samples = {name: [] for name in names}
                for step in range(rounds + warmup):
                    for name in names if step % 2 == 0 else names[::-1]:
                        # One DP at a time uses the same two contiguous staging buffers.
                        start = perf_counter_ns()
                        for case in cases:
                            values = prepare_decode_inputs(case, contiguous_hidden=(name == "baseline"))
                            for image in staging.fields[1:]:
                                for field, dst in image.items():
                                    if image is staging.fields[1] and field == "logit_row_indices":
                                        dst.fill_(-1)
                                    else:
                                        dst.copy_(values[field])
                        elapsed = (perf_counter_ns() - start) / 1000
                        expected = cases[-1]["embedding"][:, None, :].expand(-1, FLASH.hc_mult, -1).float()
                        assert all(torch.equal(image["x_hc"], expected) for image in staging.fields[1:])
                        if step >= warmup:
                            samples[name].append(elapsed)
                results.append(dict(context=context, active_dps=active_dps, rows=tokens, capacity=16,
                                    byte_exact=True, avoided_temporary_bytes=active_dps * expected.nbytes,
                                    median_us={name: median(values) for name, values in samples.items()},
                                    samples_us=samples))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", default=120, type=int)
    parser.add_argument("--warmup", default=10, type=int)
    args = parser.parse_args()
    if min(args.rounds, args.warmup) < 1:
        parser.error("Use positive sample counts")
    torch.set_num_threads(4)
    report = dict(scope="Verify target host staging, four Torch threads; excludes transfers and device graph",
                  passed=True, rounds=args.rounds, warmup=args.warmup, cases=measure(args.rounds, args.warmup))
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
