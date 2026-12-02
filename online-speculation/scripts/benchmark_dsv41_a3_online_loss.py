#!/usr/bin/env python3
"""Compare resident A3 TV/KL kernels against a pinned baseline and Torch FP64."""

import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter_ns

from models.deepseek_v4_1_flash_a3.config import FLASH, MAX_LOGIT_ROWS
from models.deepseek_v4_1_flash_a3.orthrus_draft.online import loss_kernels
import pypto.language as pl
from pypto.backend import BackendType
from pypto.runtime import ChipWorker, ExecutionMode, RunConfig
import torch

ROWS, VOCAB = MAX_LOGIT_ROWS, FLASH.vocab_size


def entry(factory):
    compute = factory(ROWS, VOCAB, input_fp32=True, inline=True)

    @pl.jit
    def loss(student: pl.Tensor[[ROWS, VOCAB], pl.FP32],
             teacher: pl.Tensor[[ROWS, VOCAB], pl.FP32],
             gradient: pl.Out[pl.Tensor[[ROWS, VOCAB], pl.BF16]],
             losses: pl.Out[pl.Tensor[[ROWS, 8], pl.FP32]],
             valid: pl.Scalar[pl.INT32]):
        return compute(student, teacher, gradient, losses, valid, valid)

    return loss


def golden(student, teacher, count, kind):
    s = student[:count].double().requires_grad_(True)
    sp, tp = s.log_softmax(1), teacher[:count].double().log_softmax(1)
    per_row = ((sp.exp() - tp.exp()).abs().sum(1) * .5 if kind == "tv"
               else (tp.exp() * (tp - sp)).sum(1)) / count
    gradient, = torch.autograd.grad(per_row.sum(), s)
    if kind == "tv":
        probs, teacher_probs = sp.detach().exp(), tp.exp()
        greater, less = probs > teacher_probs, probs < teacher_probs
        pos_mass = (probs * greater).sum(dim=1, keepdim=True)
        neg_mass = (probs * less).sum(dim=1, keepdim=True)
        half_tie = (probs * (~greater & ~less)).sum(dim=1, keepdim=True) * .5
        centered = torch.where(greater, neg_mass + half_tie,
                               torch.where(less, -pos_mass - half_tie, (neg_mass - pos_mass) * .5))
        stable = probs * centered / count
        torch.testing.assert_close(gradient, stable, rtol=1e-10, atol=1e-12)
        gradient = stable
    return per_row.detach(), gradient


def load_module(path, suffix):
    name = loss_kernels.__package__ + "." + suffix
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=Path(loss_kernels.__file__))
    parser.add_argument("--saturated-tv", action="store_true",
                        help="Include student maxima with logit gaps of 12, 20, 30 and 40")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-log", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(1)

    baseline = load_module(args.baseline, "_baseline_tv")
    candidate = load_module(args.candidate, "_candidate_tv")
    cfg = RunConfig(backend_type=BackendType.Ascend910B, execution_mode=ExecutionMode.ONBOARD, device_id=args.device)
    rng = torch.Generator().manual_seed(41129)
    s, t = (torch.randn((ROWS, VOCAB), generator=rng) for _ in range(2))
    # Exact ties and shifted logits with peaks in both vocabulary boundary tiles.
    t[0].copy_(s[0])
    s[1, 0], t[1, -1] = 12., 11.
    s[2].add_(23.)
    t[2].sub_(17.)
    if args.saturated_tv:
        for row, gap in enumerate((12., 20., 30., 40.), 3):
            s[row].fill_(-gap)
            s[row, 0] = 0.
            t[row].fill_(-20.)
            t[row, 1] = 0.
            t[row, 0] = -5.872
    g = torch.empty_like(s, dtype=torch.bfloat16)
    loss = torch.empty((ROWS, 8), dtype=torch.float32)
    compiled = {
        kind: [entry(getattr(module, "make_" + kind)).compile(s, t, g, loss, ROWS, config=cfg)
               for module in (baseline, candidate)]
        for kind in ("tv", "kl")
    }
    print("Loss kernels compiled", flush=True)
    cases, invocations = [], []
    with ChipWorker(cfg) as worker:
        tensors = [worker.alloc_tensor(h.shape, h.dtype) for h in (s, t, g, loss)]
        for h, d in zip((s, t), tensors[:2], strict=True):
            worker.copy_to(d.data_ptr, h.data_ptr(), h.nbytes)
        for kind, programs in compiled.items():
            for count in (1, 7, 15):
                samples = {"prior": [], "candidate": []}
                for step in range(args.warmup + args.rounds):
                    for i in (0, 1) if step % 2 == 0 else (1, 0):
                        mode = tuple(samples)[i]
                        start = perf_counter_ns()
                        worker.run(programs[i], *tensors, count, config=cfg)
                        elapsed = (perf_counter_ns() - start) / 1000
                        invocations.append((len(cases), mode) if step >= args.warmup else None)
                        if step >= args.warmup:
                            samples[mode].append(elapsed)
                reference_loss, reference_grad = golden(s, t, count, kind)
                errors = {}
                prior_grad = prior_loss = None
                for i, mode in enumerate(samples):
                    worker.run(programs[i], *tensors, count, config=cfg)
                    invocations.append(None)
                    for h, d in zip((g, loss), tensors[2:], strict=True):
                        worker.copy_from(h.data_ptr(), d.data_ptr, h.nbytes)
                    assert torch.count_nonzero(g[count:]) == torch.count_nonzero(loss[count:]) == 0
                    torch.testing.assert_close(loss[:count, 0].double(), reference_loss, atol=2e-6, rtol=2e-5)
                    torch.testing.assert_close(g[:count].double(), reference_grad, atol=5e-6, rtol=.01)
                    extrema = []
                    if kind == "tv" and args.saturated_tv:
                        for row in range(3, min(count, 7)):
                            expected = reference_grad[row, 0].item()
                            actual = g[row, 0].float().item()
                            relative = abs(expected - actual) / abs(expected)
                            if mode == "candidate":
                                assert relative < .01, (row, expected, actual, relative)
                            extrema.append(dict(row=row, expected=expected, actual=actual, relative=relative))
                    errors[mode] = dict(loss_max_abs=(loss[:count, 0] - reference_loss).abs().max().item(),
                                        grad_max_abs=(g[:count] - reference_grad).abs().max().item(),
                                        saturated_peak_gradients=extrema)
                    if mode == "prior":
                        prior_grad, prior_loss = g.clone(), loss.clone()
                exact = torch.equal(g, prior_grad) and torch.equal(loss, prior_loss)
                if kind == "kl":
                    assert exact, "KL control must match the pinned baseline"
                cases.append(dict(kind=kind, active_rows=count, exact=exact, fp64_errors=errors,
                                  samples_us=samples,
                                  median_us={mode: median(values) for mode, values in samples.items()}))
    if args.trace_log:
        pat = re.compile(r"inv=(\d+).*name=chip.run.runner_run.device_wall ts=\d+ dur=(\d+) clk=dev")
        with args.trace_log.open(errors="replace") as stream:
            spans = {int(m[1]): int(m[2]) / 1000 for line in stream if (m := pat.search(line))}
        assert set(spans) == set(range(1, len(invocations) + 1)), (len(spans), len(invocations))
        for case in cases:
            case["device_samples_us"] = {"prior": [], "candidate": []}
        for invocation, label in enumerate(invocations, 1):
            if label is not None:
                index, mode = label
                cases[index]["device_samples_us"][mode].append(spans[invocation])
        for case in cases:
            case["device_median_us"] = {m: median(v) for m, v in case["device_samples_us"].items()}
    result = dict(passed=True, rounds=args.rounds, warmup=args.warmup, device=args.device,
                  logits_dtype="float32", gradient_dtype="bfloat16", shape=[ROWS, VOCAB],
                  tile=loss_kernels.loss_vocabulary_tile(VOCAB), seed=41129, saturated_tv=args.saturated_tv,
                  golden="Torch FP64 signed mass for TV and autograd for KL", gradient_tolerance=dict(atol=5e-6, rtol=.01),
                  loss_tolerance=dict(atol=2e-6, rtol=2e-5),
                  sources={name: sha256(file.read_bytes()).hexdigest()
                           for name, file in (("prior", args.baseline), ("candidate", args.candidate))},
                  cases=cases)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
