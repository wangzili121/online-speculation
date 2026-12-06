"""Time the 64-row target verifier vocabulary projection and exact greedy merge."""

import json
import os
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter_ns

import pypto.language as pl
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from pypto.runtime.distributed_runner import _assemble_chip_callables
from safetensors import safe_open
import torch

from serving.model import MAX_MIXED_LAUNCH_BLOCKS, linear_bf16_m64, packed_greedy_inline
from serving.orthrus.kernels.greedy import project_greedy_rows

ROWS, HIDDEN, VOCAB, DECISIONS = 64, 5120, 124160, 128

@pl.jit.inline
def pipelined_m64(x: pl.Tensor, w: pl.Tensor, out: pl.Tensor):
    with pl.spmd(MAX_MIXED_LAUNCH_BLOCKS, name_hint="orth_vocab_m64_pipeline"):
        for panel in pl.range(pl.tile.get_block_idx(), VOCAB // 128, MAX_MIXED_LAUNCH_BLOCKS):
            column = panel * 128
            accumulator = pl.create_tensor([ROWS, 128], dtype=pl.FP32)
            for band in pl.pipeline(HIDDEN // 512, stage=2):
                activations = pl.slice(x, [ROWS, 512], [0, band * 512])
                weights = pl.slice(w, [128, 512], [column, band * 512])
                accumulator = pl.matmul_acc(accumulator, activations, weights, b_trans=True, init_cond=band == 0)
            out[0:ROWS, column:column + 128] = pl.cast(accumulator, pl.BF16, mode="rint")


def build(mode):
    @pl.jit(auto_scope=False)
    def chip(x: pl.Tensor[[ROWS, HIDDEN], pl.BF16], w: pl.Tensor[[VOCAB, HIDDEN], pl.BF16],
             valid: pl.Tensor[[DECISIONS], pl.INT32], out: pl.InOut[pl.Tensor[[DECISIONS, VOCAB], pl.BF16]],
             decisions: pl.Out[pl.Tensor[[DECISIONS, 16], pl.FP32]], rank: pl.Scalar[pl.INT32]):
        if mode == 0:
            linear_bf16_m64(x, w, out)
            packed_greedy_inline(out, valid, decisions, rank, 1, 0)
        elif mode == 1:
            pipelined_m64(x, w, out)
            packed_greedy_inline(out, valid, decisions, rank, 1, 0)
        else:
            project_greedy_rows(x, w, out, valid, decisions, rank, ROWS, clear_inactive_tail=True)
        return out, decisions

    @pl.jit.host
    def entry(x: pl.Tensor, w: pl.Tensor, valid: pl.Tensor, out: pl.InOut[pl.Tensor],
              decisions: pl.Out[pl.Tensor], rank: pl.Scalar[pl.INT32]):
        return chip(x, w, valid, out, decisions, rank, device=0)

    return entry


def main():
    torch.manual_seed(96)
    torch.set_num_threads(4)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    sizes = [(ROWS, HIDDEN), (VOCAB, HIDDEN), (DECISIONS,), (DECISIONS, VOCAB), (DECISIONS, 16)]
    types = [torch.bfloat16, torch.bfloat16, torch.int32, torch.bfloat16, torch.float32]
    specs = [torch.empty(s, dtype=t, device="meta") for s, t in zip(sizes, types, strict=True)]
    programs, errors = {}, {}
    for mode, label in enumerate(("baseline", "pipelined", "fused")):
        try:
            prog = build(mode).compile(*specs, 1, config=config)
            _assemble_chip_callables(prog)
            programs[label] = prog
        except Exception as err:
            if mode == 0:
                raise
            errors[label] = "\n".join(line for line in str(err).splitlines() if "error:" in line.lower())[:2400] or str(err)[-1200:]
    print("compiled", list(programs), "errors", errors, flush=True)
    if os.environ["COMPILE_ONLY"] == "1":
        return 0
    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    inventory = subprocess.check_output(["/usr/local/sbin/npu-smi", "info"], text=True)
    if f"No running processes found in NPU {card}" not in inventory:
        return 75
    Path(os.environ["ORTHRUS_DEVICE_ADMISSION"]).touch()
    model = Path(os.environ["WEIGHT_FIXTURE_ROOT"])
    mapping = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    name = "lm_head.weight"
    with safe_open(str(model / mapping[name]), framework="pt", device="cpu") as shard:
        weights = shard.get_slice(name)[VOCAB:2 * VOCAB]
    x = torch.randn(sizes[0], dtype=torch.bfloat16) * 0.1
    x[0].zero_()
    x[-1, 0] = float("nan")
    x[-2, 0] = float("inf")
    mask = torch.zeros(DECISIONS, dtype=torch.int32)
    host_logits = torch.empty(sizes[3], dtype=torch.bfloat16).share_memory_()
    host_decisions = torch.empty(sizes[4], dtype=torch.float32).share_memory_()
    cases = {}
    labels = list(programs)
    with DistributedWorker(list(programs.values()), config=config, persistent=True,
                           inherited_host_tensors=[host_logits, host_decisions]) as worker:
        dx = worker.alloc_tensor(x.shape, x.dtype, init=x)
        dw = worker.alloc_tensor(weights.shape, weights.dtype, init=weights)
        dv = worker.alloc_tensor(mask.shape, mask.dtype)
        dout = worker.alloc_tensor(host_logits.shape, host_logits.dtype)
        dd = worker.alloc_tensor(host_decisions.shape, host_decisions.dtype)
        for active in (32, 48, 56, 62, 64):
            mask.zero_()
            mask[:active] = 1
            worker.copy_to(dv.data_ptr, mask.data_ptr(), mask.nbytes)
            results, raw = {}, {k: [] for k in labels}
            base_logits = None
            for label, prog in programs.items():
                worker.run(prog, dx, dw, dv, dout, dd, 1, config=config)
                worker.copy_from(host_decisions.data_ptr(), dd.data_ptr, host_decisions.nbytes)
                results[label] = dict(records=host_decisions.clone())
                if label != "fused_decisions_only":
                    worker.copy_from(host_logits.data_ptr(), dout.data_ptr, host_logits.nbytes)
                    if base_logits is None:
                        base_logits = host_logits[:ROWS].view(torch.int16).clone()
                    results[label]["logits_exact"] = torch.equal(base_logits, host_logits[:ROWS].view(torch.int16))
            assert results["baseline"]["records"][0, :3].tolist() == [VOCAB, 0, 1]
            if active == ROWS:
                assert results["baseline"]["records"][ROWS - 2:ROWS, :3].tolist() == [[-1, 0, 2], [-1, 0, 2]]
            for trial in range(14):
                first = trial % len(labels)
                for label in labels[first:] + labels[:first]:
                    start = perf_counter_ns()
                    worker.run(programs[label], dx, dw, dv, dout, dd, 1, config=config)
                    if trial >= 2:
                        raw[label].append((perf_counter_ns() - start) * 1e-6)
            expected = results["baseline"]["records"].view(torch.int32)
            cases[active] = {}
            for label, result in results.items():
                exact = torch.equal(expected, result.pop("records").view(torch.int32))
                cases[active][label] = dict(**result, exact=exact, median_ms=median(raw[label]), raw_ms=raw[label])
                print(active, label, cases[active][label]["exact"], cases[active][label]["median_ms"], flush=True)
    Path("target-m64-vocab-pipelined.json").write_text(json.dumps(
        dict(complete=True, card=card, shard_rank=1, vocab=VOCAB, hidden=HIDDEN, rows=ROWS, packed_decisions=DECISIONS, cases=cases, errors=errors),
        indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
