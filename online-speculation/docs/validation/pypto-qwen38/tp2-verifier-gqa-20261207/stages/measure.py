"""Isolate score, probability and PV errors on a single verifier block."""

import json
import os
from pathlib import Path
import runpy
import sys

import pypto.language as pl
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from pypto.runtime.distributed_runner import _assemble_chip_callables
import torch

if not Path("gqa_candidates.py").exists():
    runpy.run_path("generate_candidates.py", run_name="__main__")
from gqa_candidates import verify_q8_stages


@pl.jit(auto_scope=False)
def chip(q: pl.Tensor[[8, 3072], pl.BF16], gate: pl.Tensor[[8, 3072], pl.BF16],
         count: pl.Tensor[[1], pl.INT32], offset: pl.Tensor[[1], pl.INT32],
         pos: pl.Tensor[[1], pl.INT32], slots: pl.Tensor[[1], pl.INT32],
         table: pl.Tensor[[1, 1], pl.INT32],
         key: pl.Tensor[[1, 2, 1, 128, 256], pl.BF16], value: pl.Tensor[[1, 2, 1, 128, 256], pl.BF16],
         out: pl.Out[pl.Tensor[[8, 3072], pl.BF16]], trace: pl.Out[pl.Tensor[[640, 256], pl.FP32]]):
    verify_q8_stages(q, gate, count, offset, pos, slots, table, key, value, out, trace, 0, 0)


@pl.jit.host
def host(q: pl.Tensor[[8, 3072], pl.BF16], gate: pl.Tensor[[8, 3072], pl.BF16],
         count: pl.Tensor[[1], pl.INT32], offset: pl.Tensor[[1], pl.INT32],
         pos: pl.Tensor[[1], pl.INT32], slots: pl.Tensor[[1], pl.INT32],
         table: pl.Tensor[[1, 1], pl.INT32],
         key: pl.Tensor[[1, 2, 1, 128, 256], pl.BF16], value: pl.Tensor[[1, 2, 1, 128, 256], pl.BF16],
         out: pl.Out[pl.Tensor[[8, 3072], pl.BF16]], trace: pl.Out[pl.Tensor[[640, 256], pl.FP32]]):
    chip(q, gate, count, offset, pos, slots, table, key, value, out, trace, device=0)


def main():
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(27524)
    q, g = [torch.randn((8, 3072), generator=generator).bfloat16() for _ in range(2)]
    cache_shape = (1, 2, 1, 128, 256)
    k, v = [torch.randn(cache_shape, generator=generator).bfloat16() for _ in range(2)]
    k[..., 8:, :] = torch.nan
    v[..., 8:, :] = torch.nan
    metadata = [torch.tensor([number], dtype=torch.int32) for number in (8, 0, 0, 0)]
    inputs = [q, g, *metadata, torch.zeros((1,1), dtype=torch.int32), k, v]
    output = torch.empty_like(q).share_memory_()
    observed = torch.empty((640, 256)).share_memory_()
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    program = host.compile(*(torch.empty_like(tensor, device="meta") for tensor in [*inputs, output, observed]), config=config)
    _assemble_chip_callables(program)
    if "--compile-only" in sys.argv:
        return
    hist = []
    with DistributedWorker([program], config=config, persistent=True,
                           inherited_host_tensors=[output, observed]) as worker:
        operands = [worker.alloc_tensor(tensor.shape, tensor.dtype, init=tensor) for tensor in inputs]
        final = worker.alloc_tensor(output.shape, output.dtype)
        stages = worker.alloc_tensor(observed.shape, observed.dtype)
        for trial in range(5):
            worker.run(program, *operands, final, stages, config=config)
            worker.copy_from(observed.data_ptr(), stages.data_ptr, observed.nbytes)
            worker.copy_from(output.data_ptr(), final.data_ptr, output.nbytes)
            trace = observed.reshape(5, 2, 64, 256)
            for head in range(2):
                q_rows = q.reshape(8, 2, 6, 256)[:, head].reshape(48, 256).float()
                gate_rows = g.reshape(8, 2, 6, 256)[:, head].reshape(48, 256).float()
                keys = k[0, head, 0, :8].float()
                values = v[0, head, 0, :8].float()
                score = (q_rows @ keys.T).bfloat16().float()
                scaled = (score / 16).bfloat16().float()
                seen = torch.arange(8)[None, :] <= (torch.arange(48) // 6)[:, None]
                masked = scaled.masked_fill(~seen, -torch.inf)
                mass = torch.exp(masked - masked.amax(1, keepdim=True))
                # Compute PV with the exact BF16 probability handoff as well as the reference.
                actual_mass = trace[3, head, :48, :8].clone()
                reference_pv = mass.bfloat16().float() @ values
                reconstructed_pv = actual_mass @ values
                actual_pv = trace[4, head, :48].clone()
                accurate_mass = mass.bfloat16().float()
                linear = (actual_pv / mass.sum(1, keepdim=True)).bfloat16().float()
                expected = (linear * torch.sigmoid(gate_rows).bfloat16().float()).bfloat16().float()
                final_rows = output.reshape(8, 2, 6, 256)[:, head].reshape(48, 256).float()
                observed_errors = {
                    "q_pack": (q_rows - trace[0, head, :48]).abs().amax(1),
                    "gate_pack": (gate_rows - trace[1, head, :48]).abs().amax(1),
                    "qk": (score - trace[2, head, :48, :8]).abs().amax(1),
                    "mass": (accurate_mass - actual_mass).abs().amax(1),
                    "pv": (reference_pv - actual_pv).abs().amax(1),
                    "pv_given_stored_mass": (reconstructed_pv - actual_pv).abs().amax(1),
                    "other_probability": trace[3, head, :48, 8:128].abs().amax(1),
                    "final_given_pv": (expected - final_rows).abs().amax(1),
                }
                hist.append(dict(trial=trial, head=head, row_errors={name: error.tolist() for name, error in observed_errors.items()}))
        for tensor in [*operands, final, stages]:
            worker.free_tensor(tensor)
    Path("stages.json").write_text(json.dumps(dict(card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                                source=os.environ["MODEL_SOURCE_SHA256"], stages=hist), indent=2) + "\n")
    for row in hist[:2]:
        print(row["trial"], row["head"], {name: max(values) for name, values in row["row_errors"].items()})


if __name__ == "__main__":
    main()
