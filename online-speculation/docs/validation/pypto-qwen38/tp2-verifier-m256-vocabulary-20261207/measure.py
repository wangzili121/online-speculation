"""Check the paired greedy vocabulary kernel against the target M64/K512 path."""

import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import monotonic_ns

import pypto.language as pl
from pypto.ir import DistributedConfig
from pypto.runtime import DistributedWorker, RunConfig
from pypto.runtime.distributed_runner import _assemble_chip_callables
from safetensors import safe_open
from serving import model as reference_model
from serving.model import linear_bf16_m64, packed_greedy_inline
import torch

from vocab import draft_greedy_m256


ROWS = 256
HIDDEN = 5120
VOCAB = 124160
MODEL = Path("/data/disk/models/Qwen3.8-27B")


def program(fused):
    @pl.jit(auto_scope=False)
    def chip(x: pl.Tensor[[ROWS, HIDDEN], pl.BF16],
             weights: pl.Tensor[[VOCAB, HIDDEN], pl.BF16],
             valid: pl.Tensor[[ROWS], pl.INT32],
             logits: pl.InOut[pl.Tensor[[ROWS, VOCAB], pl.BF16]],
             decisions: pl.Out[pl.Tensor[[ROWS, 16], pl.FP32]],
             rank: pl.Scalar[pl.INT32]):
        if fused:
            draft_greedy_m256(x, weights, valid, decisions, rank)
        else:
            linear_bf16_m64(x, weights, logits)
            packed_greedy_inline(logits, valid, decisions, rank, 1, 0)
        return logits, decisions

    @pl.jit.host
    def forward(x: pl.Tensor[[ROWS, HIDDEN], pl.BF16],
                weights: pl.Tensor[[VOCAB, HIDDEN], pl.BF16],
                valid: pl.Tensor[[ROWS], pl.INT32],
                logits: pl.InOut[pl.Tensor[[ROWS, VOCAB], pl.BF16]],
                decisions: pl.Out[pl.Tensor[[ROWS, 16], pl.FP32]],
                rank: pl.Scalar[pl.INT32]):
        return chip(x, weights, valid, logits, decisions, rank, device=0)
    return forward


def main():
    torch.set_num_threads(2)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    specs = (((ROWS, HIDDEN), torch.bfloat16), ((VOCAB, HIDDEN), torch.bfloat16),
             ((ROWS,), torch.int32), ((ROWS, VOCAB), torch.bfloat16), ((ROWS, 16), torch.float32))
    meta = [torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in specs]
    compiled = {}
    errors = {}
    for name in ("separate", "fused"):
        try:
            kernel = program(name == "fused").compile(*meta, 0, config=config)
            _assemble_chip_callables(kernel)
            compiled[name] = kernel
        except Exception as error:
            errors[name] = str(error)
            print(name, type(error).__name__, error, flush=True)
            raise
    if "--compile-only" in sys.argv:
        return
    mapping_file = MODEL / "model.safetensors.index.json"
    mapping = json.loads(mapping_file.read_text())["weight_map"]
    name = "lm_head.weight"
    config_sha256 = hashlib.sha256((MODEL / "config.json").read_bytes()).hexdigest()
    index_sha256 = hashlib.sha256(mapping_file.read_bytes()).hexdigest()
    result = {"device": os.environ["ASCEND_RT_VISIBLE_DEVICES"], "config": config_sha256,
              "index": index_sha256, "source": hashlib.sha256(Path(reference_model.__file__).read_bytes()).hexdigest(),
              "rows": ROWS, "hidden": HIDDEN, "vocabulary_per_rank": VOCAB, "cases": [], "errors": errors}
    rng = torch.Generator().manual_seed(5447)
    x = (torch.randn((ROWS, HIDDEN), generator=rng) * 0.125).bfloat16()
    x[0].zero_()
    x[128].zero_()
    x[-1, 0] = torch.nan
    x[-2, 1] = torch.inf
    host = torch.empty((ROWS, 16), dtype=torch.float32).share_memory_()
    with DistributedWorker(list(compiled.values()), config=config, persistent=True,
                           inherited_host_tensors=[host]) as worker:
        inputs = worker.alloc_tensor(x.shape,x.dtype,init=x)
        mask = worker.alloc_tensor((ROWS,),torch.int32)
        logits = worker.alloc_tensor((ROWS,VOCAB),torch.bfloat16)
        decisions = worker.alloc_tensor(host.shape,host.dtype)
        for rank in (0, 1):
            with safe_open(str(MODEL / mapping[name]), framework="pt", device="cpu") as shard:
                weight = shard.get_slice(name)[rank * VOCAB:(rank + 1) * VOCAB]
                resident = worker.alloc_tensor(weight.shape, weight.dtype, init=weight)
            for pattern in ("full", "draft block"):
                valid = (torch.ones(ROWS, dtype=torch.int32) if pattern == "full"
                         else ((torch.arange(ROWS) % 8 != 0) & (torch.arange(ROWS) < 221)).int())
                worker.copy_to(mask.data_ptr, valid.data_ptr(), valid.nbytes)
                records, samples = {}, {key: [] for key in compiled}
                for trial in range(13):
                    for key, kernel in compiled.items():
                        begin = monotonic_ns()
                        worker.run(kernel, inputs, resident, mask, logits, decisions, rank, config=config)
                        if trial >= 3:
                            samples[key].append((monotonic_ns() - begin) / 1e6)
                        if trial == 12:
                            worker.copy_from(host.data_ptr(), decisions.data_ptr, host.nbytes)
                            records[key] = host.view(torch.int32).clone()
                row_flags = records["separate"].view(torch.float32)[:,2]
                assert row_flags[32] == (1.0 if pattern == "full" else 0.0), row_flags
                tie = records["separate"].view(torch.float32)[0,:3].tolist()
                assert tie == ([float(VOCAB * rank), 0.0, 1.0] if pattern == "full" else [-1.0,0.0,0.0]), tie
                assert (row_flags[-2:] == (2.0 if pattern == "full" else 0.0)).all(), row_flags[-2:]
                different = (records["separate"] != records["fused"]).any(1).nonzero().flatten().tolist()
                r = {"rank": rank, "mask": pattern, "valid": int(valid.sum()), "different": different,
                     "median_wall_ms": {key: median(times) for key,times in samples.items()},
                     "wall_ms": samples}
                print({k:v for k,v in r.items() if k != "wall_ms"}, flush=True)
                result["cases"].append(r)
            worker.free_tensor(resident)
        for tensor in (inputs,mask,logits,decisions):
            worker.free_tensor(tensor)
    Path("target-vocab.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
