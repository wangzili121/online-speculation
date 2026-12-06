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
from serving.model import verify_attention_groups


CANDIDATES = {
    "q4_slab16": verify_attention_groups,
    "q4_page_local_mask": verify_q4_page_local_mask,
    "q8_pipeline": verify_q8_pipeline,
}
BATCHES = (8,)
PAGE = 128
PAGE_TABLE_WIDTH = 9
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
    windows = (
        (0, (125, 252, 255, 376, 496, 504, 509, 510), (8,)),
        (113, (247, 255, 384, 509, 772, 900, 1009, 1021), (8, 4, 7, 1, 0, 5, 2, 8)),
        (0, (1016, 1017, 1018, 1019, 1020, 1021, 1022, 1023), (8,)),
        (0, (247, 255, 384, 509, 772, 900, 1009, 1021), (8, 4, 7, 1, 0, 5, 2, 8)),
        (113, (247, 255, 384, 509, 772, 900, 1009, 1021), (8,)),
        (0, (247, 255, 384, 509, 772, 900, 1009, 1021), (8,)),
    )
    minimum, starts, lengths = windows[scenario]
    positions = torch.tensor([starts[i % len(starts)] for i in range(batch)], dtype=torch.int32)
    counts = torch.tensor([lengths[i % len(lengths)] for i in range(batch)], dtype=torch.int32)
    offsets = (counts.cumsum(0) - counts).int()
    slots = torch.randperm(batch, generator=generator).int()
    tables = torch.randperm(batch * PAGE_TABLE_WIDTH, generator=generator).int().reshape(batch, PAGE_TABLE_WIDTH)
    cache = [torch.randn(shapes[7][0], generator=generator).bfloat16() for _ in range(2)]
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
    assert names[0] == "q4_slab16" and set(names) <= CANDIDATES.keys()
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
                if mode == "q4_slab16":
                    raise
                errors[f"{batch}/{mode}"] = repr(error)
                print("Candidate compile error", errors[f"{batch}/{mode}"], flush=True)
    Path("compile-results.json").write_text(json.dumps(errors, indent=2) + "\n")
    return results


def cpu_verifier(inputs, minimum):
    q, gate, counts, offsets, positions, slots, tables, kpool, vpool = inputs
    output = torch.zeros_like(q)
    for count, offset, position, slot in zip(counts.tolist(), offsets.tolist(),
                                              positions.tolist(), slots.tolist(), strict=True):
        for head in range(2):
            pages = tables[slot].long()
            all_keys = kpool[0, head, pages].reshape(-1, HEAD_SIZE)
            all_values = vpool[0, head, pages].reshape(-1, HEAD_SIZE)
            for query in range(count):
                row = offset + query
                start_col = head * 6 * HEAD_SIZE
                stop_col = start_col + 6 * HEAD_SIZE
                qhead = q[row, start_col:stop_col].reshape(6, HEAD_SIZE).float()
                gates = gate[row, start_col:stop_col].reshape(6, HEAD_SIZE).float()
                running_max = torch.full((6, 1), -1e30)
                denominator = torch.zeros_like(running_max)
                value_sum = torch.zeros_like(qhead)
                for lo in range(minimum // PAGE * PAGE, position + query + 1, PAGE):
                    begin = max(lo, minimum)
                    end = min(lo + PAGE, position + query + 1)
                    keys = all_keys[begin:end].float()
                    values = all_values[begin:end].float()
                    scores = (qhead @ keys.T).bfloat16()
                    scaled = (scores.float() / 16).bfloat16().float()
                    new_max = torch.maximum(running_max, scaled.amax(dim=1, keepdim=True))
                    adjustment = torch.exp(running_max - new_max)
                    mass = torch.exp(scaled - new_max)
                    denominator = denominator * adjustment + mass.sum(dim=1, keepdim=True)
                    value_sum = adjustment * value_sum + mass.bfloat16().float() @ values
                    running_max = new_max
                weighted = (value_sum / denominator.clamp(min=1.0)).bfloat16().float()
                output[row, start_col:stop_col] = (weighted * torch.sigmoid(gates).bfloat16().float()).bfloat16().flatten()
    return output


def benchmark_case(worker, config, compiled, host, batch, scenario):
    tensors, minimum = fixture(batch, scenario)
    resident = [worker.alloc_tensor(tensor.shape, tensor.dtype, init=tensor) for tensor in tensors]
    output = {mode: worker.alloc_tensor(host.shape, host.dtype, init=torch.full_like(host, torch.nan))
              for mode in compiled}
    durations = {mode: [] for mode in compiled}
    final = {}
    try:
        for trial in range(5):
            for mode, kernel in compiled.items():
                start = monotonic_ns()
                worker.run(kernel, *resident, output[mode], minimum, config=config)
                if trial >= 2:
                    durations[mode].append((monotonic_ns() - start) / 1e3)
                if trial == 4:
                    worker.copy_from(host.data_ptr(), output[mode].data_ptr, host.nbytes)
                    final[mode] = host.clone()
    finally:
        for tensor in [*resident, *output.values()]:
            worker.free_tensor(tensor)
    baseline = final["q4_slab16"]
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
    interesting = torch.arange(baseline.shape[0]) < int(tensors[2].sum())
    result["per_token"] = {}
    for mode, value in final.items():
        difference = (baseline.float() - value.float()).abs()
        result["per_token"][mode] = {
            "max_abs": difference[interesting].amax(dim=-1).tolist(),
            "different": (baseline.view(torch.int16) != value.view(torch.int16))[interesting].sum(dim=-1).tolist(),
            "nonfinite": (~value[interesting].isfinite()).sum(dim=-1).tolist(),
        }
    result["cpu_torch_max_abs"] = {}
    for floor in sorted({0, minimum}):
        reference = cpu_verifier(tensors, floor)
        residual = {mode: (value.float() - reference.float()).abs().amax(1)
                    for mode, value in final.items()}
        result["cpu_torch_max_abs"][floor] = {
            mode: [float(diff[start:start + length].max()) if length else None
                   for start, length in zip(tensors[3].tolist(), tensors[2].tolist(), strict=True)]
            for mode, diff in residual.items()
        }
    print(batch, scenario, result["different_bits"], result["cpu_torch_max_abs"], flush=True)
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
            for scenario in (1, 3, 4, 5):
                cases.append(benchmark_case(worker, config, compiled, host[batch], batch, scenario))
    summary = {"card": os.environ["ASCEND_RT_VISIBLE_DEVICES"], "cases": cases,
               "model_source_sha256": os.environ.get("MODEL_SOURCE_SHA256"),
               "compile_errors": json.loads(Path("compile-results.json").read_text())}
    Path("gqa-scan-results.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
