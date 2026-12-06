"""Compare the deployed causal verifier scan with candidate page packing and Q8 grouping."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import monotonic_ns

if not Path("gqa_candidates.py").exists():
    import runpy
    runpy.run_path("generate_candidates.py", run_name="__main__")

import torch
import pypto.language as pl
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from pypto.runtime.distributed_runner import _assemble_chip_callables
from gqa_candidates import verify_q4_page_local_mask, verify_q8_pipeline


CANDIDATES = {
    "q4_page_local_mask": verify_q4_page_local_mask,
    "q8_pipeline": verify_q8_pipeline,
}
BATCHES = tuple(map(int, os.environ.get("ORTHRUS_GQA_BATCHES", "1,8,32").split(",")))
SCENARIOS = tuple(map(int, os.environ.get("ORTHRUS_GQA_SCENARIOS", "0,1,2,3").split(",")))
PAGE = 128
PAGE_TABLE_WIDTH = 129
HEAD_SIZE = 256
Q_WIDTH = 3072
LAYERS = 1


def make_program(batch, verify):
    rows = batch * 8
    blocks = batch * PAGE_TABLE_WIDTH

    @pl.jit(auto_scope=False)
    def chip(q: pl.Tensor[[rows, Q_WIDTH], pl.BF16],
             gate: pl.Tensor[[rows, Q_WIDTH], pl.BF16],
             counts: pl.Tensor[[batch], pl.INT32], offsets: pl.Tensor[[batch], pl.INT32],
             positions: pl.Tensor[[batch], pl.INT32], slots: pl.Tensor[[batch], pl.INT32],
             tables: pl.Tensor[[batch, PAGE_TABLE_WIDTH], pl.INT32],
             kpool: pl.Tensor[[LAYERS, 2, blocks, PAGE, HEAD_SIZE], pl.BF16],
             vpool: pl.Tensor[[LAYERS, 2, blocks, PAGE, HEAD_SIZE], pl.BF16],
             out: pl.Out[pl.Tensor[[rows, Q_WIDTH], pl.BF16]],
             minimum: pl.Scalar[pl.INT32]):
        verify(q, gate, counts, offsets, positions, slots, tables, kpool, vpool, out, 0, minimum)

    @pl.jit.host
    def host(q: pl.Tensor[[rows, Q_WIDTH], pl.BF16],
             gate: pl.Tensor[[rows, Q_WIDTH], pl.BF16],
             counts: pl.Tensor[[batch], pl.INT32], offsets: pl.Tensor[[batch], pl.INT32],
             positions: pl.Tensor[[batch], pl.INT32], slots: pl.Tensor[[batch], pl.INT32],
             tables: pl.Tensor[[batch, PAGE_TABLE_WIDTH], pl.INT32],
             kpool: pl.Tensor[[LAYERS, 2, blocks, PAGE, HEAD_SIZE], pl.BF16],
             vpool: pl.Tensor[[LAYERS, 2, blocks, PAGE, HEAD_SIZE], pl.BF16],
             out: pl.Out[pl.Tensor[[rows, Q_WIDTH], pl.BF16]],
             minimum: pl.Scalar[pl.INT32]):
        chip(q, gate, counts, offsets, positions, slots, tables, kpool, vpool, out, minimum, device=0)

    return host


def specs(batch):
    q = ((batch * 8, Q_WIDTH), torch.bfloat16)
    control = ((batch,), torch.int32)
    table = ((batch, PAGE_TABLE_WIDTH), torch.int32)
    cache = ((LAYERS, 2, batch * PAGE_TABLE_WIDTH, PAGE, HEAD_SIZE), torch.bfloat16)
    return [q, q, control, control, control, control, table, cache, cache, q]


def fixture(batch, scenario):
    generator = torch.Generator().manual_seed(6177 + batch)
    shapes = specs(batch)
    q = torch.randn(shapes[0][0], generator=generator).bfloat16()
    gate = torch.randn(shapes[1][0], generator=generator).bfloat16()
    contexts = (1024, 4096, 16384, 16384)
    length = contexts[scenario]
    starts = tuple(length + shift for shift in (-3, -8, -2, -256, -129, -121, -512, -1))
    lengths = (8,) if scenario < 3 else (8, 4, 7, 1, 0, 5, 2, 8)
    minimum = 0 if scenario < 3 else 113
    positions = torch.tensor([starts[i % len(starts)] for i in range(batch)], dtype=torch.int32)
    counts = torch.tensor([lengths[i % len(lengths)] for i in range(batch)], dtype=torch.int32)
    offsets = (counts.cumsum(0) - counts).int()
    slots = torch.randperm(batch, generator=generator).int()
    tables = torch.randperm(batch * PAGE_TABLE_WIDTH, generator=generator).int().reshape(batch, PAGE_TABLE_WIDTH)
    cache = [torch.empty(shapes[7][0], dtype=torch.bfloat16).normal_(generator=generator) for _ in range(2)]
    for position, count, slot in zip(positions.tolist(), counts.tolist(), slots.tolist(), strict=True):
        if count:
            end = position + count
            page, used = divmod(end, PAGE)
            if used:
                physical = int(tables[slot, page])
                for tensor in cache:
                    tensor[0, :, physical, used:] = torch.nan
        else:
            for tensor in cache:
                tensor[0, :, tables[slot].long()] = torch.nan
    return [q, gate, counts, offsets, positions, slots, tables, *cache], minimum


def compile_programs(config):
    names = os.environ.get("ORTHRUS_GQA_CANDIDATES", ",".join(CANDIDATES)).split(",")
    assert names[0] == "q4_page_local_mask" and set(names) <= CANDIDATES.keys()
    results = {}
    errors = {}
    for batch in BATCHES:
        metadata = [torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in specs(batch)]
        results[batch] = {}
        for mode in names:
            verify = CANDIDATES[mode]
            print(f"Compiling batch={batch} mode={mode}", flush=True)
            try:
                compiled = make_program(batch, verify).compile(*metadata, 0, config=config)
                _assemble_chip_callables(compiled)
                results[batch][mode] = compiled
            except Exception as error:
                if mode == "q4_page_local_mask":
                    raise
                errors[f"{batch}/{mode}"] = repr(error)
                print("Candidate compile error", errors[f"{batch}/{mode}"], flush=True)
    Path("compile-results.json").write_text(json.dumps(errors, indent=2) + "\n")
    return results


def benchmark_case(worker, config, compiled, host, batch, scenario):
    tensors, minimum = fixture(batch, scenario)
    resident = [worker.alloc_tensor(tensor.shape, tensor.dtype, init=tensor) for tensor in tensors]
    output = {mode: worker.alloc_tensor(host.shape, host.dtype, init=torch.full_like(host, torch.nan))
              for mode in compiled}
    durations = {mode: [] for mode in compiled}
    final = {}
    try:
        for trial in range(13):
            for mode, kernel in compiled.items():
                start = monotonic_ns()
                worker.run(kernel, *resident, output[mode], minimum, config=config)
                if trial >= 3:
                    durations[mode].append((monotonic_ns() - start) / 1e3)
                if trial == 12:
                    worker.copy_from(host.data_ptr(), output[mode].data_ptr, host.nbytes)
                    final[mode] = host.clone()
    finally:
        for tensor in [*resident, *output.values()]:
            worker.free_tensor(tensor)
    baseline = final["q4_page_local_mask"]
    assert baseline.isfinite().all() and torch.count_nonzero(baseline), (batch, scenario)
    result = {
        "batch": batch, "scenario": scenario, "positions": tensors[4].tolist(),
        "counts": tensors[2].tolist(), "minimum_position": minimum,
        "wall_median_us": {mode: median(samples) for mode, samples in durations.items()},
        "wall_samples_us": durations,
        "different_bits": {mode: int((baseline.view(torch.int16) != value.view(torch.int16)).sum())
                           for mode, value in final.items()},
        "nonfinite": {mode: int((~value.isfinite()).sum()) for mode, value in final.items()},
    }
    result["exact"] = all(count == 0 for count in result["different_bits"].values())
    print(batch, scenario, result["different_bits"], result["nonfinite"], result["wall_median_us"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    programs = compile_programs(config)
    if args.compile_only:
        return
    host = {batch: torch.empty((batch * 8, Q_WIDTH), dtype=torch.bfloat16).share_memory_()
            for batch in BATCHES}
    cases = []
    with DistributedWorker([kernel for group in programs.values() for kernel in group.values()],
                           config=config, persistent=True, inherited_host_tensors=list(host.values())) as worker:
        for batch, compiled in programs.items():
            for scenario in SCENARIOS:
                cases.append(benchmark_case(worker, config, compiled, host[batch], batch, scenario))
    summary = {"card": os.environ["ASCEND_RT_VISIBLE_DEVICES"], "cases": cases,
               "model_source_sha256": os.environ.get("MODEL_SOURCE_SHA256"),
               "compile_errors": json.loads(Path("compile-results.json").read_text())}
    Path("gqa-scan-results.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
