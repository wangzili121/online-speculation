#!/usr/bin/env python3
"""Verify that a persistent Draft worker sees updates to its inherited token counts."""

import argparse
import json

import pypto.language as pl
from pypto.backend import BackendType
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, ExecutionMode, RunConfig, StackedDeviceTensor
import torch


@pl.jit(auto_scope=False)
def capture_when_active(
    counts: pl.Tensor[[16], pl.INT32],
    tape: pl.InOut[pl.Tensor[[16, 64], pl.FP32]],
    capture_owner: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
):
    count = pl.read(counts, [rank])
    group = rank // 4 * 4
    if count != 0 and group == capture_owner:
        with pl.spmd(16, name_hint="draft_count_regression"):
            row = pl.tile.get_block_idx()
            tape[row:row + 1, :] = pl.full([1, 64], dtype=pl.FP32, value=1.)


@pl.jit.host
def dispatch(
    counts: pl.Tensor[[16], pl.INT32],
    tape: pl.InOut[pl.Tensor[[1, 16, 64], pl.FP32]],
    capture_owner: pl.Scalar[pl.INT32],
    execute_layers: pl.Scalar[pl.INT32],
):
    if execute_layers != 0:
        capture_when_active(counts, tape[0], capture_owner, 0, device=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--simulator", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)

    mode = ExecutionMode.SIM if args.simulator else ExecutionMode.ONBOARD
    config = RunConfig(backend_type=BackendType.Ascend910B, execution_mode=mode,
                       distributed_config=DistributedConfig(device_ids=[args.device], num_sub_workers=0))
    program = dispatch.compile(config=config)
    counts = torch.zeros(16, dtype=torch.int32).share_memory_()
    initial = torch.full((16, 64), -1., dtype=torch.float32)
    observed = torch.empty_like(initial)
    cases = []
    with DistributedWorker([program], config, persistent=True,
                           inherited_host_tensors=(counts,)) as worker:
        tensor = worker.alloc_tensor(initial.shape, initial.dtype, init=initial, worker_id=0)
        tape = StackedDeviceTensor((tensor,), (1, 16, 64), (0,))
        worker.run(program, counts, tape, -1, 0, config=config)
        for count, owner, expected in ((16, -1, -1.), (16, 0, 1.), (0, 0, -1.), (16, 0, 1.)):
            counts[0] = count
            worker.copy_to(tensor.data_ptr, initial.data_ptr(), initial.nbytes, worker_id=0)
            worker.run(program, counts, tape, owner, 1, config=config)
            worker.copy_from(observed.data_ptr(), tensor.data_ptr, observed.nbytes, worker_id=0)
            torch.testing.assert_close(observed, torch.full_like(observed, expected), rtol=0, atol=0)
            cases.append(dict(count=count, capture_owner=owner, tape_value=expected))
    print(json.dumps(dict(passed=True, simulator=args.simulator, cases=cases)), flush=True)


if __name__ == "__main__":
    main()
