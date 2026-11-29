"""Check strict-prefix writes in the patched native convolution kernel."""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import pypto
import pypto.language as pl
import torch
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from serving.model import ORTHRUS_VERIFY_PREFIX_SNAPSHOTS, conv_update

from blockspec.pypto_qwen38.baseline import runtime_identity

HIDDEN = 5120
LAYER = 47
SLOTS = (3, 17)
HISTORY = (32, 48, 4, HIDDEN)


@pl.jit
def conv_prefix(projected: pl.Tensor, weights: pl.Tensor, counts: pl.Tensor,
                offsets: pl.Tensor, slots: pl.Tensor, state: pl.InOut[pl.Tensor],
                snapshots: pl.InOut[pl.Tensor], out: pl.Out[pl.Tensor],
                mode: pl.Scalar[pl.INT32], max_count: pl.Scalar[pl.INT32]):
    return conv_update(projected, weights, counts, offsets, slots, state, snapshots, out, LAYER, mode, max_count)


@pl.jit.host
def host(projected: pl.Tensor, weights: pl.Tensor, counts: pl.Tensor,
         offsets: pl.Tensor, slots: pl.Tensor, state: pl.InOut[pl.Tensor],
         snapshots: pl.InOut[pl.Tensor], out: pl.Out[pl.Tensor],
         mode: pl.Scalar[pl.INT32], max_count: pl.Scalar[pl.INT32]):
    conv_prefix(projected, weights, counts, offsets, slots, state, snapshots, out, mode, max_count, device=0)


def run(path):
    if not ORTHRUS_VERIFY_PREFIX_SNAPSHOTS or path.exists():
        raise ValueError("patched OneServing module and fresh output path required")
    torch.set_num_threads(2)
    rng = torch.Generator().manual_seed(52829)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0], num_sub_workers=0))
    specs = [((16, HIDDEN), torch.bfloat16), ((4, HIDDEN), torch.bfloat16)]
    specs += [((4,), torch.int32)] * 3
    specs += [(HISTORY, torch.bfloat16), ((4, *HISTORY), torch.bfloat16), ((16, HIDDEN), torch.bfloat16)]
    program = host.compile(*(torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in specs),
                           1, 4, config=config)
    warmup, repeats = 4, 24
    report = dict(runtime=runtime_identity(pypto), scope="native convolution write audit", warmup=warmup,
                  repeats=repeats, state_shape=HISTORY, physical_rows=16, logical_slots=SLOTS, cases=[])
    with DistributedWorker([program], config=config) as worker:
        buffers = [worker.alloc_tensor(shape, dtype) for shape, dtype in specs]
        projected = torch.randn((16, HIDDEN), generator=rng).bfloat16()
        weights = torch.randn((4, HIDDEN), generator=rng).bfloat16()
        original = [torch.randn((4, HIDDEN), generator=rng).bfloat16() for _ in SLOTS]
        sentinel = torch.full_like(original[0], 99.)

        def write(index, x, row=0):
            worker.copy_to(buffers[index].data_ptr, x.data_ptr(), x.nbytes, dst_offset=row * x.nbytes)

        def read(index, shape, row=0):
            x = torch.empty(shape, dtype=specs[index][1])
            worker.copy_from(x.data_ptr(), buffers[index].data_ptr, x.nbytes, src_offset=row * x.nbytes)
            return x

        write(0, projected)
        write(1, weights)
        for lengths in ((1, 0), (2, 4), (4, 3), (4, 4)):
            a, b = lengths
            write(2, torch.tensor([a, b, 0, 0], dtype=torch.int32))
            write(3, torch.tensor([0, a, a + b, a + b], dtype=torch.int32))
            write(4, torch.tensor([*SLOTS, 0, 0], dtype=torch.int32))

            def dispatch(mode):
                for slot, tensor in zip(SLOTS, original, strict=True):
                    write(5, tensor, slot * 48 + LAYER)
                start = time.perf_counter_ns()
                worker.run(program, *buffers, mode, max(lengths))
                return (time.perf_counter_ns() - start) / 1000

            output, state = {}, {}
            for mode in (1, 2):
                for slot in SLOTS:
                    for row in range(4):
                        write(6, sentinel, (row * 32 + slot) * 48 + LAYER)
                dispatch(mode)
                output[mode] = read(7, (16, HIDDEN))
                state[mode] = []
                query_start = 0
                for index, (slot, count) in enumerate(zip(SLOTS, lengths, strict=True)):
                    history = torch.cat((original[index], projected[query_start:query_start + count]))
                    query_start += count
                    final_state = read(5, (4, HIDDEN), slot * 48 + LAYER)
                    assert torch.equal(final_state, history[-4:])
                    state[mode].append(final_state)
                    for row in range(4):
                        written = row < count - (mode == 2)
                        actual = read(6, (4, HIDDEN), (row * 32 + slot) * 48 + LAYER)
                        expected = history[row + 1:row + 5] if written else sentinel
                        assert torch.equal(actual, expected), (mode, slot, row)
            assert torch.equal(output[1], output[2])
            assert all(torch.equal(u, v) for u, v in zip(state[1], state[2], strict=True))
            for _ in range(warmup):
                for mode in (1, 2):
                    dispatch(mode)
            samples = {mode: [] for mode in (1, 2)}
            for i in range(repeats):
                for mode in (1, 2) if i % 2 == 0 else (2, 1):
                    samples[mode].append(dispatch(mode))
            report["cases"].append(dict(lengths=lengths, output_and_state_bitwise_equal=True,
                                        exact_written_and_unwritten_snapshot_rows=True,
                                        resident_median_us={m: median(t) for m, t in samples.items()},
                                        resident_samples_us=samples))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
