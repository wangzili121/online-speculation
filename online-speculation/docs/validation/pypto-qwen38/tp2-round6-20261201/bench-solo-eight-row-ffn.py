"""Measure the solo K8 draft FFN with only eight live rows and real weights."""

from hashlib import sha256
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

from serving.model import ffn_gate_up_nz_m16_streaming, ffn_gate_up_nz_m16_active, rms_norm
from serving.orthrus.kernels.projection import orthrus_m16_row_projection, orthrus_m16_partial_down
from serving.weight import interleave_gate_up, pack_nz_matrix


ROWS, HIDDEN, INNER, BANKS = 16, 5120, 8704, 20
ACTIVE = 8
CASES = (("baseline", 0), ("masked_gate_down", 1), ("narrow_gate_epilogue", 2),
         ("narrow_gate_epilogue_cached", 3), ("partial_down", 4))


def build(mode):
    @pl.jit.inline(auto_scope=False)
    def gate_pad_slice(hidden: pl.Tensor, weight: pl.Tensor[[1, 17408, 5120], pl.BF16, pl.NZ],
                       middle: pl.Tensor, worker: pl.Scalar[pl.INDEX]):
        for panel in pl.range(worker, 68, 64):
            gacc = pl.create_tensor([1,16,128], pl.FP32)
            uacc = pl.create_tensor([1,16,128], pl.FP32)
            for k in pl.pipeline(0,20,stage=2):
                x = pl.slice(hidden, [16,256], [0, k*256])
                g = pl.slice(weight, [1,128,256], [0,panel*256,k*256])
                u = pl.slice(weight, [1,128,256], [0,panel*256+128,k*256])
                gacc = pl.matmul_acc(gacc,x,g,b_trans=True,init_cond=k==0)
                uacc = pl.matmul_acc(uacc,x,u,b_trans=True,init_cond=k==0)
            # Keep the true M16 multiply and both original BF16 rounding points.
            gate = pl.cast(pl.slice(pl.cast(pl.reshape(gacc,[16,128]),pl.BF16,mode="rint"),
                                    [ACTIVE,128],[0,0]),pl.FP32)
            up = pl.cast(pl.slice(pl.cast(pl.reshape(uacc,[16,128]),pl.BF16,mode="rint"),
                                  [ACTIVE,128],[0,0]),pl.FP32)
            e = pl.exp(pl.neg(pl.abs(gate)))
            positive = pl.cmp(gate,0.0,cmp_type=5)
            sig = pl.div(pl.sub(e,pl.mul(positive,pl.sub(e,1.0))),pl.add(e,1.0),high_precision=True)
            activated = pl.cast(pl.mul(gate,sig),pl.BF16,mode="rint")
            middle[0:ACTIVE,panel*128:panel*128+128] = pl.cast(pl.mul(pl.cast(activated,pl.FP32),up),
                                                               pl.BF16,mode="rint")
        return middle

    @pl.jit.inline(auto_scope=False)
    def cached_narrow(hidden: pl.Tensor, weight: pl.Tensor[[1, 17408, 5120], pl.BF16, pl.NZ],
                      middle: pl.Tensor):
        for worker in pl.spmd(64,name_hint="orthrus_m16_gate_narrow_cached"):
            gate_pad_slice(hidden,weight,middle,worker)

    @pl.jit.inline(auto_scope=False)
    def streaming_narrow(hidden: pl.Tensor, weight: pl.Tensor[[1, 17408, 5120], pl.BF16, pl.NZ],
                         middle: pl.Tensor):
        for worker in pl.spmd(64,name_hint="orthrus_m16_gate_narrow_stream"):
            pl.set_cache_policy(weight,pl.CachePolicy.BYPASS)
            gate_pad_slice(hidden,weight,middle,worker)

    @pl.jit(auto_scope=False)
    def compute(x: pl.Tensor[[BANKS * ROWS, HIDDEN], pl.BF16],
                paired: pl.Tensor[[BANKS, 2 * INNER, HIDDEN], pl.BF16, pl.NZ],
                down: pl.Tensor[[BANKS * HIDDEN, INNER], pl.BF16],
                gamma: pl.Tensor[[BANKS,HIDDEN], pl.FP32],
                y: pl.InOut[pl.Tensor[[BANKS * ROWS, HIDDEN], pl.FP32]]):
        for i in pl.range(BANKS):
            with pl.scope():
                source = pl.slice(x, [ROWS, HIDDEN], [i * ROWS, 0])
                gate = pl.slice(paired, [1, 2 * INNER, HIDDEN], [i, 0, 0])
                dest = pl.slice(y, [ROWS, HIDDEN], [i * ROWS, 0])
                projection = pl.slice(down, [HIDDEN, INNER], [i * HIDDEN, 0])
                middle = pl.create_tensor([ROWS, INNER], pl.BF16)
                normed = pl.create_tensor([ROWS, HIDDEN], pl.BF16)
                scale = pl.slice(gamma,[1,HIDDEN],[i,0])
                if i > 0:
                    mixed = pl.create_tensor([ROWS, HIDDEN], pl.BF16)
                    with pl.spmd(HIDDEN // 128, name_hint="orthrus_link_ffn_layers"):
                        col = pl.tile.get_block_idx() * 128
                        previous = pl.slice(y, [ACTIVE, 128], [(i - 1) * ROWS, col])
                        mix = pl.cast(previous, pl.BF16, mode="rint")
                        mixed[:ACTIVE, col:col + 128] = mix
                        mixed[ACTIVE:ROWS, col:col + 128] = pl.slice(
                            source, [ROWS - ACTIVE, 128], [ACTIVE, col])
                    rms_norm(mixed,scale,normed,128)
                else:
                    rms_norm(source,scale,normed,128)
                if mode == 1:
                    ffn_gate_up_nz_m16_active(normed, gate, middle, ACTIVE)
                elif mode == 2:
                    streaming_narrow(normed,gate,middle)
                elif mode == 3:
                    cached_narrow(normed,gate,middle)
                else:
                    ffn_gate_up_nz_m16_streaming(normed, gate, middle)
                if mode == 0:
                    orthrus_m16_row_projection(middle, projection, dest, 17)
                else:
                    orthrus_m16_partial_down(middle, projection, dest, ACTIVE)
        return y

    @pl.jit.host
    def entry(x: pl.Tensor, paired: pl.Tensor, down: pl.Tensor, gamma: pl.Tensor, y: pl.InOut[pl.Tensor]):
        return compute(x, paired, down, gamma, y, device=0)

    return entry


def main():
    torch.manual_seed(743)
    torch.set_num_threads(4)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    layout = ((BANKS * ROWS, HIDDEN), (BANKS, 2 * INNER, HIDDEN), (BANKS * HIDDEN, INNER),
              (BANKS,HIDDEN), (BANKS * ROWS, HIDDEN))
    types = (torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.float32, torch.float32)
    spec = [torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in zip(layout, types, strict=True)]
    binaries, errors = {}, {}
    for name, mode in CASES:
        try:
            program = build(mode).compile(*spec, config=config)
            _assemble_chip_callables(program)
        except Exception as error:
            if name == "baseline":
                raise
            errors[name] = str(error)[-1000:]
        else:
            binaries[name] = program
    assert len(binaries) > 1, errors
    print("Compiled", list(binaries), "errors", errors, flush=True)
    if os.environ["COMPILE_ONLY"] == "1":
        return 0

    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    inventory = subprocess.check_output(["/usr/local/sbin/npu-smi", "info"], text=True)
    if f"No running processes found in NPU {card}" not in inventory:
        return 75
    checkpoint = Path(os.environ["WEIGHT_FIXTURE_ROOT"])
    index = (checkpoint / "model.safetensors.index.json").read_bytes()
    weights = json.loads(index)["weight_map"]

    def read(layer, name, selection):
        key = f"model.language_model.layers.{layer}.mlp.{name}_proj.weight"
        with safe_open(str(checkpoint / weights[key]), framework="pt", device="cpu") as shard:
            return shard.get_slice(key)[selection]

    x = torch.randn(layout[0], dtype=torch.bfloat16)
    x.view(BANKS,ROWS,HIDDEN)[:,ACTIVE:].zero_()
    host = torch.empty(layout[-1],dtype=torch.float32).share_memory_()
    weights_norm = []
    for layer in range(BANKS):
        name = f"model.language_model.layers.{layer}.post_attention_layernorm.weight"
        with safe_open(str(checkpoint / weights[name]), framework="pt",device="cpu") as shard:
            weights_norm.append(shard.get_tensor(name).float())
    gamma = 1.0 + torch.stack(weights_norm)
    with DistributedWorker(list(binaries.values()), config=config, persistent=True,
                           inherited_host_tensors=[host]) as worker:
        dx = worker.alloc_tensor(x.shape, x.dtype, init=x)
        dpair = worker.alloc_tensor(layout[1], torch.bfloat16)
        ddown = worker.alloc_tensor(layout[2], torch.bfloat16)
        dgamma = worker.alloc_tensor(gamma.shape, gamma.dtype, init=gamma)
        dest = worker.alloc_tensor(host.shape, host.dtype)
        for layer in range(BANKS):
            select = slice(0, INNER)
            pair = pack_nz_matrix(interleave_gate_up(read(layer, "gate", select), read(layer, "up", select)))
            down = read(layer, "down", (slice(None), select)).contiguous()
            worker.copy_to(dpair.data_ptr, pair.data_ptr(), pair.nbytes, dst_offset=layer * pair.nbytes)
            worker.copy_to(ddown.data_ptr, down.data_ptr(), down.nbytes, dst_offset=layer * down.nbytes)

        outputs, times = {}, {name: [] for name in binaries}
        for name, program in binaries.items():
            worker.run(program, dx, dpair, ddown, dgamma, dest, config=config)
            worker.copy_from(host.data_ptr(), dest.data_ptr, host.nbytes)
            values = host.view(BANKS,ROWS,HIDDEN)[:,:ACTIVE]
            assert torch.isfinite(values).all() and torch.count_nonzero(values)
            outputs[name] = values.clone()
        order = list(binaries)
        for repeat in range(16):
            start = repeat % len(order)
            for name in order[start:] + order[:start]:
                began = perf_counter_ns()
                worker.run(binaries[name], dx, dpair, ddown, dgamma, dest, config=config)
                if repeat >= 2:
                    times[name].append((perf_counter_ns() - began) / 1e6)

    baseline = outputs["baseline"]
    report = dict(complete=True, physical_card=card, rows=ROWS, hidden=HIDDEN, intermediate=INNER,
                  banks=BANKS, active_rows=ACTIVE, serial_rmsnorm=True, error=errors, model_index_sha256=sha256(index).hexdigest(),
                  configurations=CASES, cases={})
    for name, value in outputs.items():
        stats = dict(fp32_exact=torch.equal(baseline, value), bf16_exact=torch.equal(baseline.bfloat16(), value.bfloat16()),
                     max_abs=float((baseline - value).abs().max()), median_ms=median(times[name]), raw_ms=times[name])
        report["cases"][name] = stats
        print(name, stats["fp32_exact"], stats["median_ms"], flush=True)
    Path("solo-eight-row-ffn.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
