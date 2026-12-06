"""Compare the wide draft gate/up and SwiGLU on real TP-local parameters."""

from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import pypto.language as pl
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from pypto.runtime.distributed_runner import _assemble_chip_callables
import torch

from serving.model import ffn_gate_up_nz_m128, prefill_gate_up_pair_rows
from fusion import gate_up_paired_m256
from serving.weight import TextWeights, interleave_gate_up, pack_nz_matrix


OUT, HIDDEN, HALF = 17408, 5120, 8704
MODEL = Path("/data/disk/wangzili/orthrus-qwen38-eval-model-1d4bf0f")
VARIANTS = ("reference_pair", "single_scope", "two_m128")


def make_program(mode):
    use_m128 = mode == VARIANTS[2]
    fused = mode == VARIANTS[1]
    rows = 256

    @pl.jit(auto_scope=False)
    def chip(x: pl.Tensor, weight: pl.Tensor[[1, OUT, HIDDEN], pl.BF16, pl.NZ],
             out: pl.Out[pl.Tensor]):
        if use_m128:
            out = ffn_gate_up_nz_m128(x, weight, out, 16, 64, 128, tail_only=False)
        elif fused:
            out = gate_up_paired_m256(x, weight, out)
        else:
            out = prefill_gate_up_pair_rows(x, weight, out)
        return out

    @pl.jit.host
    def host(x: pl.Tensor[[rows, HIDDEN], pl.BF16], weight: pl.Tensor[[1, OUT, HIDDEN], pl.BF16],
             out: pl.Out[pl.Tensor[[rows, HALF], pl.BF16]]):
        return chip(x, weight, out, device=0)

    return rows, host


def main():
    torch.set_num_threads(4)
    generator = torch.Generator().manual_seed(6032)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    bf16 = torch.bfloat16
    rows, programs = [], []
    for mode in VARIANTS:
        n, call = make_program(mode)
        program = call.compile(torch.empty((n, HIDDEN), dtype=bf16, device="meta"),
                               torch.empty((1, OUT, HIDDEN), dtype=bf16, device="meta"),
                               torch.empty((n, HALF), dtype=bf16, device="meta"), config=config)
        _assemble_chip_callables(program)
        rows.append(n)
        programs.append(program)
    if "--compile-only" in sys.argv:
        return
    store = TextWeights(MODEL)
    results = []
    x = torch.randn((256, HIDDEN), generator=generator).bfloat16()
    output = [torch.empty((n, HALF), dtype=bf16).share_memory_() for n in rows]
    with DistributedWorker(programs, config=config, persistent=True, inherited_host_tensors=output) as worker:
        inputs = worker.alloc_tensor(x.shape, x.dtype, init=x)
        returned = [worker.alloc_tensor(t.shape, t.dtype) for t in output]
        for layer in (0, 31, 63):
            gate, up = [store.layer(layer, f"mlp.{value}_proj.weight")[:HALF] for value in ("gate", "up")]
            data = pack_nz_matrix(interleave_gate_up(gate, up)).unsqueeze(0)
            weights = worker.alloc_tensor(data.shape, data.dtype, init=data)
            try:
                timings = [[] for name in VARIANTS]
                for trial in range(25):
                    # Rotate launch order so all variants see the same warm-up.
                    for order in range(len(VARIANTS)):
                        i = (order + trial) % len(VARIANTS)
                        start = perf_counter_ns()
                        worker.run(programs[i], inputs, weights, returned[i], config=config)
                        if trial >= 5:
                            timings[i].append((perf_counter_ns() - start) / 1000)
                for host, device in zip(output, returned, strict=True):
                    worker.copy_from(host.data_ptr(), device.data_ptr, host.nbytes)
                    assert bool(torch.isfinite(host).all()) and bool(host.count_nonzero())
                reference = output[0].float()
                checks = []
                for out in output:
                    test = out
                    checks.append(dict(equal=torch.equal(test, output[0]),
                                       max_abs=float((test.float() - reference).abs().max()),
                                       sha256=sha256(test.view(torch.uint8).numpy()).hexdigest()))
                row = dict(layer=layer, sample_us=timings, median_us=[median(t) for t in timings], precision=checks)
                results.append(row)
                print(row["layer"], row["median_us"], row["precision"], flush=True)
            finally:
                worker.free_tensor(weights)
    Path("draft-m256-paired-swiglu.json").write_text(json.dumps(
        dict(complete=True, card=os.environ["ASCEND_RT_VISIBLE_DEVICES"], variants=VARIANTS,
             rank=0, shape=[256, HIDDEN, HALF], dtype="BF16", cases=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
