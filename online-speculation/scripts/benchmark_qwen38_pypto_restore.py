"""Compare resident GDN prefix restore with native OneServing on one A2 rank."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
import time

import pypto
import pypto.language as pl
import torch
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from serving.model import restore_state

from blockspec.pypto_qwen38.baseline import runtime_identity
from blockspec.pypto_qwen38.tp2_restore import make_restore_prefix_state
from summarize_qwen38_pypto_profile import summarize

CONV = (48, 4, 5120)
STATE = (48, 24, 128, 128)


@pl.jit.host
def native(ids: pl.Tensor, counts: pl.Tensor, conv_snap: pl.Tensor, state_snap: pl.Tensor,
           conv: pl.InOut[pl.Tensor], state: pl.InOut[pl.Tensor]):
    restore_state(ids, counts, conv_snap, state_snap, conv, state, device=0)


def candidate_host(tile):
    restore_prefix_state = make_restore_prefix_state(tile)

    @pl.jit.host
    def candidate(ids: pl.Tensor, counts: pl.Tensor, conv_snap: pl.Tensor, state_snap: pl.Tensor,
                  conv: pl.InOut[pl.Tensor], state: pl.InOut[pl.Tensor], entries: pl.Scalar[pl.INT32]):
        restore_prefix_state(ids, counts, conv_snap, state_snap, conv, state, entries, device=0)

    return candidate


def run(path, tune_tiles):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0], num_sub_workers=0))
    specs = [((32,), torch.int32)] * 2 + [
        ((4, 32, *CONV), torch.bfloat16), ((4, 32, 48, 3072, 128), torch.float32),
        ((32, *CONV), torch.bfloat16), ((32, *STATE), torch.float32)]
    meta = [torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in specs]
    tiles = {"t64": 64, "t32": 32, "t128": 128} if tune_tiles else {"t64": 64}
    programs = {"native": native.compile(*meta, config=config)}
    for name, tile in tiles.items():
        programs[name] = candidate_host(tile).compile(*meta, 4, config=config)
    warmup, repeats, profiles = 4, 20, 3
    cases = [[(0, 3, 1)], [(0, 3, 3), (1, 17, 1)], [(1, 17, 4), (3, 3, 2)]]
    report = dict(scope="resident TP2-local GDN prefix restore", runtime=runtime_identity(pypto),
                  shapes={"conv": [32, *CONV], "gdn": [32, *STATE], "snapshot_depth": 4},
                  dtypes={"conv": "BF16", "gdn": "FP32"}, warmup=warmup,
                  repeats=repeats, profile_repeats=profiles, state_tiles=tiles, cases=[])
    with DistributedWorker(list(programs.values()), config=config) as worker:
        ids, counts, conv_snap, state_snap, conv, state = [
            worker.alloc_tensor(shape, dtype) for shape, dtype in specs]
        generator = torch.Generator().manual_seed(255)
        source = [torch.randn(shape, dtype=dtype, generator=generator)
                  for shape, dtype in ((CONV, torch.bfloat16), (STATE, torch.float32))]
        check = [torch.empty_like(x) for x in source]

        def write(handle, tensor, index=0):
            worker.copy_to(handle.data_ptr, tensor.data_ptr(), tensor.nbytes, dst_offset=index * tensor.nbytes)

        def assert_equal(handle, expected, destination, index):
            worker.copy_from(destination.data_ptr(), handle.data_ptr, destination.nbytes,
                             src_offset=index * destination.nbytes)
            assert torch.equal(expected, destination)

        def populate(slot, step):
            data = [x * (slot + step + 1) for x in source]
            index = (step - 1) * 32 + slot
            for buf, tensor in zip((conv_snap, state_snap), data, strict=True):
                write(buf, tensor, index)
            return data

        unrelated = 23
        for buf, tensor in zip((conv, state), source, strict=True):
            write(buf, tensor, unrelated)
        for controls in cases:
            entry_count = max(j for j, _, _ in controls) + 1
            slots, accepted = (torch.full((32,), -1, dtype=torch.int32) for _ in range(2))
            expected = {}
            for index, slot, step in controls:
                slots[index], accepted[index] = slot, step
                expected[slot] = populate(slot, step)
            write(ids, slots)
            write(counts, accepted)

            def dispatch(variant, dispatch_config=config):
                suffix = (entry_count,) if variant != "native" else ()
                start = time.perf_counter_ns()
                worker.run(programs[variant], ids, counts, conv_snap, state_snap, conv, state,
                           *suffix, config=dispatch_config)
                return (time.perf_counter_ns() - start) / 1000

            for variant in programs:
                # Write a known different value so a missing store cannot pass either arm.
                for _, slot, _ in controls:
                    for buf, tensor in zip((conv, state), source, strict=True):
                        write(buf, tensor, slot)
                dispatch(variant)
                for _, slot, step in controls:
                    for i, (buf, snap) in enumerate(zip((conv, state), (conv_snap, state_snap), strict=True)):
                        assert_equal(buf, expected[slot][i], check[i], slot)
                        assert_equal(snap, expected[slot][i], check[i], (step - 1) * 32 + slot)
                        assert_equal(buf, source[i], check[i], unrelated)
            for _ in range(warmup):
                for variant in programs:
                    dispatch(variant)
            samples = {v: [] for v in programs}
            for i in range(repeats):
                for v in programs if i % 2 == 0 else reversed(programs):
                    samples[v].append(dispatch(v))
            windows = {v: [] for v in programs}
            for v, program in programs.items():
                for _ in range(profiles):
                    dispatch(v, replace(config, enable_chip_swimlane=1))
                    traces = Path(program.output_dir).rglob("merged_swimlane*.json")
                    trace = max(traces, key=lambda p: p.stat().st_mtime_ns)
                    windows[v].append(summarize(json.loads(trace.read_text()))["device_task_window_us"])
            report["cases"].append(dict(
                controls=controls, entry_count=entry_count, restored_bitwise=True,
                snapshot_and_unrelated_slot_bitwise=True, resident_us=samples, device_us=windows,
                resident_median_us={v: median(t) for v, t in samples.items()},
                device_median_us={v: median(t) for v, t in windows.items()}))
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tune-tiles", action="store_true")
    args = parser.parse_args()
    run(args.output, args.tune_tiles)
