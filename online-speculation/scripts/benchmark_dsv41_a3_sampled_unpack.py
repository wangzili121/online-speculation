#!/usr/bin/env python3
"""Pair Verify host readback decoding with identical compact sampler packets."""

import argparse
import ctypes
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import torch
from models.deepseek_v4_1_flash_a3 import config as C
from models.deepseek_v4_1_flash_a3.packed import PackedSession, RequestHandle


def measure(args):
    spec = spec_from_file_location("models.deepseek_v4_1_flash_a3._packed_baseline", args.baseline)
    before = module_from_spec(spec)
    spec.loader.exec_module(before)
    images = {rank: torch.arange(C.MAX_LOGIT_ROWS * C.SAMPLED_IDS_PAD, dtype=torch.int32).reshape(
        C.MAX_LOGIT_ROWS, C.SAMPLED_IDS_PAD,
    ) + rank * 1000 for rank in range(0, C.EP_SIZE, C.TP_SIZE)}
    for image in images.values():
        image[:, C.SAMPLED_FINITE_COLUMN] = 1

    def copy_from(dst, src, size, *, worker_id):
        assert src == images[worker_id].data_ptr()
        ctypes.memmove(dst, src, size)

    graphs = SimpleNamespace(
        host_io={"packed_sampled_ids": torch.empty_like(images[0])},
        ranks=[{}, {rank: {"sampled_ids": SimpleNamespace(data_ptr=values.data_ptr())}
                    for rank, values in images.items()}],
        runtime=SimpleNamespace(copy_from=copy_from),
    )
    sessions = {"baseline": before.PackedSession(graphs, 2, 512, (128, 16)),
                "one_unpack": PackedSession(graphs, 2, 512, (128, 16))}
    cases = []
    for owners in (1, 2, C.DP_SIZE):
        for rows in (1, 4, 8, C.MAX_LOGIT_ROWS):
            selections = []
            for dp in range(owners):
                first = RequestHandle(f"{dp}:0", dp, 0)
                second = RequestHandle(f"{dp}:1", dp, 1)
                selections.extend((first if row < (rows + 1) // 2 else second, dp * C.TP_SIZE, row)
                                  for row in range(rows))
            reference = {}
            for handle, rank, row in selections:
                reference.setdefault(handle, []).append(int(images[rank][row, 0]))
            samples = {name: [] for name in sessions}
            order = tuple(sessions)
            for step in range(args.warmup + args.rounds):
                for name in order if step % 2 == 0 else order[::-1]:
                    start = perf_counter_ns()
                    result = sessions[name]._read_sampled_ids(selections)
                    elapsed = (perf_counter_ns() - start) / 1000
                    assert list(result.items()) == list(reference.items())
                    if step >= args.warmup:
                        samples[name].append(elapsed)
            images[0][rows - 1, C.SAMPLED_FINITE_COLUMN] = 0
            for session in sessions.values():
                try:
                    session._read_sampled_ids(selections)
                except FloatingPointError as exc:
                    assert str(exc) == "Nonfinite target logits"
                else:
                    raise AssertionError("Nonfinite flag accepted")
            images[0][rows - 1, C.SAMPLED_FINITE_COLUMN] = 1
            cases.append(dict(owners=owners, rows_per_owner=rows, ids_exact=True, nonfinite_rejected=True,
                              median_us={name: median(values) for name, values in samples.items()},
                              samples_us=samples))
    return dict(passed=True, scope="host unpack with in-process copy", torch=torch.__version__,
                packet_columns=C.SAMPLED_IDS_PAD, warmup=args.warmup, rounds=args.rounds, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=200)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = measure(args)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(passed=True, cases=len(report["cases"]))))


if __name__ == "__main__":
    main()
