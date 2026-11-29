"""Compare exact C1A gradient statistics with/without fused device reduction."""

import argparse
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re
from statistics import median
from threading import Lock
from time import perf_counter

import torch



def compare_a3(args):
    from models.deepseek_v4_1_flash_a3.orthrus_draft.online.optimizer_kernels import make_reduce
    from pypto.backend import BackendType
    from pypto.runtime import ChipWorker, ExecutionMode, RunConfig

    spec = spec_from_file_location(
        "models.deepseek_v4_1_flash_a3.orthrus_draft.online._optimizer_baseline", args.a3_reduce_baseline,
    )
    prior = module_from_spec(spec)
    spec.loader.exec_module(prior)
    config = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD,
                       device_id=args.device)
    generator = torch.Generator().manual_seed(41131)
    torch.set_num_threads(2)
    cases = []
    for rows in (1, 32, 35, 40, 63, 64, 65, 2048, 2240, 2560):
        groups = (rows + 63) // 64
        sums = torch.rand((rows, 8), generator=generator)
        flags = torch.ones_like(sums)
        flags[::129, 2] = 0
        result = (torch.empty(groups, 8), torch.empty(groups, 8))
        operands = sums, flags, *result
        versions = {"baseline": prior.make_reduce, "current": make_reduce}
        graphs = {}
        for name, factory in versions.items():
            graph, count = factory(rows)
            assert count == groups
            graphs[name] = graph.resident_entry.compile(*operands, config=config)
        samples = {name: [] for name in versions}
        expected = (torch.nn.functional.pad(sums, (0, 0, 0, groups * 64 - rows)).view(groups, 64, 8).sum(1),
                    torch.nn.functional.pad(flags, (0, 0, 0, groups * 64 - rows), value=1.).view(groups, 64, 8).amin(1))
        errors = 0.0
        with ChipWorker(config) as worker:
            handles = [worker.alloc_tensor(value.shape, value.dtype, init=value) for value in operands]
            output = {}
            for step in range(args.warmup + args.rounds):
                order = tuple(graphs)
                for name in order if step % 2 == 0 else order[::-1]:
                    start = perf_counter()
                    worker.run(graphs[name], *handles, config=config)
                    elapsed = (perf_counter() - start) * 1000
                    if step >= args.warmup:
                        samples[name].append(elapsed)
                    for tensor, handle in zip(result, handles[2:], strict=True):
                        worker.copy_from(tensor.data_ptr(), handle.data_ptr, tensor.nbytes)
                    output[name] = tuple(actual.clone() for actual in result)
                    torch.testing.assert_close(result[0], expected[0], atol=2e-5, rtol=1e-6)
                    assert torch.equal(result[1], expected[1])
                    errors = max(errors, float((result[0] - expected[0]).abs().max()))
                assert all(torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                           for a, b in zip(output["baseline"], output["current"], strict=True))
            sums[0, 0] = float("inf")
            sums[-1, 1] = float("nan")
            flags[0, 0] = flags[-1, 1] = 0
            for tensor, handle in zip((sums, flags), handles[:2], strict=True):
                worker.copy_to(handle.data_ptr, tensor.data_ptr(), tensor.nbytes)
            for name in graphs:
                worker.run(graphs[name], *handles, config=config)
                for tensor, handle in zip(result, handles[2:], strict=True):
                    worker.copy_from(tensor.data_ptr(), handle.data_ptr, tensor.nbytes)
                output[name] = tuple(actual.clone() for actual in result)
            for a, b in zip(output["baseline"], output["current"], strict=True):
                torch.testing.assert_close(a, b, atol=0., rtol=0., equal_nan=True)
            assert torch.isposinf(result[0][0, 0]) and torch.isnan(result[0][-1, 1])
            assert result[1][0, 0] == result[1][-1, 1] == 0

        cases.append(dict(input_rows=rows, groups=groups, columns=8, max_abs_vs_torch=errors,
                          byte_exact=True, nonfinite_exact=True, samples_ms=samples,
                          median_ms={name: median(times) for name, times in samples.items()}))
    report = dict(passed=True, warmup=args.warmup, rounds=args.rounds, device=args.device, seed=41131, cases=cases)
    if args.trace_log:
        pattern = re.compile(r"inv=(\d+).*name=chip.run.runner_run.device_wall ts=\d+ dur=(\d+) clk=dev")
        spans = {}
        with args.trace_log.open(errors="replace") as lines:
            for line in lines:
                if match := pattern.search(line):
                    assert int(match[1]) not in spans
                    spans[int(match[1])] = int(match[2]) / 1000
        steps = args.warmup + args.rounds
        assert set(spans) == set(range(1, (2 * steps + 2) * len(cases) + 1))
        for index, case in enumerate(cases):
            samples = {"baseline": [], "current": []}
            order = tuple(samples)
            for step in range(args.warmup, steps):
                first = (2 * steps + 2) * index + 2 * step + 1
                for i, name in enumerate(order if step % 2 == 0 else order[::-1]):
                    samples[name].append(spans[first + i])
            case.update(device_samples_us=samples, device_median_us={name: median(v) for name, v in samples.items()})
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps([dict(rows=c["input_rows"], median_ms=c["median_ms"]) for c in cases]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--a3-reduce-baseline", type=Path, help="Pinned A3 optimizer_kernels.py")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--trace-log", type=Path)
    args = parser.parse_args()
    if args.a3_reduce_baseline:
        if min(args.rounds, args.warmup) < 1:
            parser.error("Require positive warmup and timed round counts")
        compare_a3(args)
        return
    from blockspec.pypto_dsv41_optimizer_programs import make_gradient_statistics, make_reduce, make_stats
    from blockspec.pypto_dsv41_runtime import ResidentDraftAttention, native
    torch.manual_seed(41131)
    torch.set_num_threads(4)
    shapes = ((5120, 1280), (1280,), (1280, 8192), (5120, 512), (512,), (16,), (2, 1024, 4096), (2048, 5120))
    with native("prefill_resident").ResidentNetworkRuntime((0,), dict(dp=1, tp=1, ep=1)) as runtime:
        draft = ResidentDraftAttention.__new__(ResidentDraftAttention)
        draft.resident, draft.rank_ids, draft.native = runtime, {0: 0}, native
        draft.compile_lock, draft.programs = Lock(), {}
        draft.output = args.output
        draft.output.mkdir()
        precreated = []
        for shape in shapes:
            values = torch.randn(shape) * .01
            runtime.pin(values, (0,), readonly=True, name=f"grad/{shape}")
            precreated.append(values)

        def run(mode, shape, value):
            if mode == "fused":
                sums = runtime.workspace((1, 8), torch.float32, 0, fill=None)
                flags = runtime.workspace((1, 8), torch.float32, 0, fill=None)
                draft.execute(("fused", shape), 0, lambda: make_gradient_statistics(shape),
                              dict(value=value, sums=sums, flags=flags))
                return sums, flags
            _, count = make_stats(shape)
            sums = runtime.workspace((count, 8), torch.float32, 0, fill=None)
            flags = runtime.workspace((count, 8), torch.float32, 0, fill=None)
            draft.execute(("stats", shape), 0, lambda: make_stats(shape)[0],
                          dict(value=value, sums=sums, flags=flags))
            while count > 1:
                _, next_count = make_reduce(count)
                out_sums = runtime.workspace((next_count, 8), torch.float32, 0, fill=None)
                out_flags = runtime.workspace((next_count, 8), torch.float32, 0, fill=None)
                draft.execute(("reduce", count), 0, lambda count=count: make_reduce(count)[0],
                              dict(sums=sums, flags=flags, out_sums=out_sums, out_flags=out_flags))
                sums, flags, count = out_sums, out_flags, next_count
            return sums, flags

        def read(mode, shape, values):
            pair = tuple(runtime.read_output(tensor, 0) for tensor in run(mode, shape, values))
            runtime.release_values()
            return pair

        for shape, values in zip(shapes, precreated, strict=True):
            before, after = (read(mode, shape, values) for mode in ("old", "fused"))
            assert before[1].eq(1).all()
            assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True)), shape
        shape = shapes[0]
        bad = precreated[0].clone()
        bad[-1, -1] = float("inf")
        bad[-1, -2] = float("nan")
        runtime.pin(bad, (0,), readonly=True, name="grad/nonfinite")
        before, after = (read(mode, shape, bad) for mode in ("old", "fused"))
        assert not before[1].eq(1).all()
        assert torch.equal(before[1], after[1])
        torch.testing.assert_close(before[0], after[0], atol=0., rtol=0., equal_nan=True)

        samples = {"old": [], "fused": []}
        for _ in range(8):
            for mode in samples:
                started = perf_counter()
                for shape, values in zip(shapes, precreated, strict=True):
                    run(mode, shape, values)
                samples[mode].append((perf_counter() - started) * 1000)
                runtime.release_values()
    print(json.dumps(dict(passed=True, shapes=shapes, byte_exact=True, nonfinite="identical",
                          ms={mode: median(values) for mode, values in samples.items()})), flush=True)


if __name__ == "__main__":
    main()
