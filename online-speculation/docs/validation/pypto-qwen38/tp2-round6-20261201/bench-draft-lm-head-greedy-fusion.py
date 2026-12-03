"""Fuse BF16 draft vocabulary projection with local greedy candidates."""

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

from serving.model import linear_bf16_m16, packed_greedy_inline

ROWS, HIDDEN, VOCAB = 16, 5120, 124160
MAX_VALUE = 3.3895313892515355e38
MIN_SCORE = -3.4028234663852886e38
MISSING = 248320


def build(mode):
    @pl.jit.inline
    def fused(x: pl.Tensor, weight: pl.Tensor, output: pl.Tensor,
              valid: pl.Tensor, decisions: pl.Tensor):
        best = pl.create_tensor([1024, 16], dtype=pl.FP32)
        ids = pl.create_tensor([1024, 16], dtype=pl.INT32)
        flags = pl.create_tensor([1024, 16], dtype=pl.FP32)
        for worker in pl.spmd(64, name_hint="orth_vocab_candidates"):
            for block in pl.range(worker, VOCAB // 128, 64):
                column = block * 128
                acc = pl.create_tensor([16, 128], dtype=pl.FP32)
                for k in pl.pipeline(0, 10, stage=2):
                    lhs = pl.slice(x, [16, 512], [0, k * 512])
                    rhs = pl.slice(weight, [128, 512], [column, k * 512])
                    acc = pl.matmul_acc(acc, lhs, rhs, b_trans=True, init_cond=k == 0)
                logits = pl.cast(acc, pl.BF16, mode="rint")
                if mode == 1:
                    output[:16, column:column + 128] = logits
                x32 = pl.cast(logits, pl.FP32)
                ramp = pl.col_expand(pl.full([16, 128], dtype=pl.INT32, value=0),
                                     pl.arange(0, [1, 128], dtype=pl.INT32))
                ok = pl.row_min(pl.cmp(pl.abs(x32), MAX_VALUE, cmp_type=3))
                s = pl.row_max(x32)
                target = pl.row_expand_add(pl.full([16, 128], dtype=pl.FP32, value=0.), s)
                hit = pl.cast(pl.cmp(x32, target, cmp_type=0), pl.INT32)
                token = pl.row_min(pl.add(pl.mul(hit, pl.sub(ramp, MISSING)), MISSING))
                best[block:block + 1, :] = pl.reshape(s, [1, 16])
                ids[block:block + 1, :] = pl.reshape(token, [1, 16])
                flags[block:block + 1, :] = pl.reshape(ok, [1, 16])
        for pad in pl.spmd(54, name_hint="orth_vocab_candidates_pad"):
            i = pad + VOCAB // 128
            best[i:i + 1, :] = pl.full([1, 16], dtype=pl.FP32, value=MIN_SCORE)
            ids[i:i + 1, :] = pl.full([1, 16], dtype=pl.INT32, value=MISSING)
            flags[i:i + 1, :] = pl.full([1, 16], dtype=pl.FP32, value=1.)
        score_groups = pl.create_tensor([8, 16], dtype=pl.FP32)
        id_groups = pl.create_tensor([8, 16], dtype=pl.INT32)
        flag_groups = pl.create_tensor([8, 16], dtype=pl.FP32)
        for group in pl.spmd(8, name_hint="orth_vocab_candidate_groups"):
            values = pl.load(best, [group * 128, 0], [128, 16], target_memory=pl.MemorySpace.Vec)
            tokens = pl.load(ids, [group * 128, 0], [128, 16], target_memory=pl.MemorySpace.Vec)
            finite = pl.load(flags, [group * 128, 0], [128, 16], target_memory=pl.MemorySpace.Vec)
            scores = pl.tile.col_max(values)
            group_maxima = pl.tile.col_expand(values, scores)
            group_matches = pl.tile.cmp(values, group_maxima, cmp_type=0)
            panel = pl.tile.reshape(pl.tile.arange(0, [1, 128], dtype=pl.INT32), [128, 1])
            group_tokens = pl.tile.row_expand_add(tokens, pl.tile.mul(panel, 128))
            winners = pl.tile.col_min(pl.tile.select(group_matches, pl.cast(group_tokens, pl.FP32), 248320.0))
            pl.tile.store(scores, [group, 0], score_groups)
            pl.tile.store(pl.cast(winners, pl.INT32), [group, 0], id_groups)
            pl.tile.store(pl.tile.col_min(finite), [group, 0], flag_groups)
        for row in pl.spmd(16, name_hint="orth_vocab_pack_greedy"):
            record = pl.full([1, 16], dtype=pl.FP32, value=0.)
            pl.write(record, [0, 0], pl.cast(-1., pl.FP32))
            if pl.read(valid, [row]) != 0:
                score = pl.cast(MIN_SCORE, pl.FP32)
                token = pl.cast(MISSING, pl.INT32)
                bad = pl.cast(0, pl.INT32)
                for group in pl.range(8):
                    new_score = pl.read(score_groups, [group, row])
                    local_token = pl.read(id_groups, [group, row])
                    new_token = pl.cast(MISSING, pl.INT32)
                    if local_token < 16384:
                        new_token = pl.cast(group * 16384, pl.INT32) + local_token
                    if pl.read(flag_groups, [group, row]) != 1.0:
                        bad = pl.cast(1, pl.INT32)
                    if new_score > score:
                        score = new_score
                        token = new_token
                    elif new_score == score:
                        token = pl.min(token, new_token)
                pl.write(record, [0, 2], pl.cast(2., pl.FP32))
                if bad == 0:
                    if token < MISSING:
                        pl.write(record, [0, 0], pl.cast(token, pl.FP32))
                        pl.write(record, [0, 1], score)
                        pl.write(record, [0, 2], pl.cast(1., pl.FP32))
            decisions[row:row + 1, :] = record

    @pl.jit(auto_scope=False)
    def chip(x: pl.Tensor[[ROWS, HIDDEN], pl.BF16], w: pl.Tensor[[VOCAB, HIDDEN], pl.BF16],
             valid: pl.Tensor[[ROWS], pl.INT32], out: pl.InOut[pl.Tensor[[ROWS, VOCAB], pl.BF16]],
             decisions: pl.Out[pl.Tensor[[ROWS, 16], pl.FP32]]):
        if mode == 0:
            linear_bf16_m16(x, w, out, True)
            packed_greedy_inline(out, valid, decisions, 0, 1, 0)
        else:
            fused(x, w, out, valid, decisions)
        return out, decisions

    @pl.jit.host
    def entry(x: pl.Tensor, w: pl.Tensor, valid: pl.Tensor, out: pl.InOut[pl.Tensor],
              decisions: pl.Out[pl.Tensor]):
        return chip(x, w, valid, out, decisions, device=0)

    return entry


def main():
    torch.manual_seed(96)
    torch.set_num_threads(4)
    config = RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0]))
    sizes = [(ROWS, HIDDEN), (VOCAB, HIDDEN), (ROWS,), (ROWS, VOCAB), (ROWS, 16)]
    types = [torch.bfloat16, torch.bfloat16, torch.int32, torch.bfloat16, torch.float32]
    specs = [torch.empty(s, dtype=t, device="meta") for s, t in zip(sizes, types, strict=True)]
    programs, errors = {}, {}
    for mode, label in enumerate(("baseline", "fused_with_logits", "fused_decisions_only")):
        try:
            prog = build(mode).compile(*specs, config=config)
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
    model = Path(os.environ["WEIGHT_FIXTURE_ROOT"])
    mapping = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    name = "lm_head.weight"
    with safe_open(str(model / mapping[name]), framework="pt", device="cpu") as shard:
        weights = shard.get_slice(name)[:VOCAB]
    x = torch.randn(sizes[0], dtype=torch.bfloat16) * 0.1
    x[0].zero_()
    x[-1, 0] = float("nan")
    mask = torch.zeros(ROWS, dtype=torch.int32)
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
        for active in (1, 7, 8, 16):
            mask.zero_()
            mask[:active] = 1
            worker.copy_to(dv.data_ptr, mask.data_ptr(), mask.nbytes)
            results, raw = {}, {k: [] for k in labels}
            base_logits = None
            for label, prog in programs.items():
                worker.run(prog, dx, dw, dv, dout, dd, config=config)
                worker.copy_from(host_decisions.data_ptr(), dd.data_ptr, host_decisions.nbytes)
                results[label] = dict(records=host_decisions.clone())
                if label != "fused_decisions_only":
                    worker.copy_from(host_logits.data_ptr(), dout.data_ptr, host_logits.nbytes)
                    if base_logits is None:
                        base_logits = host_logits.view(torch.int16).clone()
                    results[label]["logits_exact"] = torch.equal(base_logits, host_logits.view(torch.int16))
            assert results["baseline"]["records"][0, :3].tolist() == [0, 0, 1]
            if active == 16:
                assert results["baseline"]["records"][-1, :3].tolist() == [-1, 0, 2]
            for trial in range(14):
                first = trial % len(labels)
                for label in labels[first:] + labels[:first]:
                    start = perf_counter_ns()
                    worker.run(programs[label], dx, dw, dv, dout, dd, config=config)
                    if trial >= 2:
                        raw[label].append((perf_counter_ns() - start) * 1e-6)
            expected = results["baseline"]["records"].view(torch.int32)
            cases[active] = {}
            for label, result in results.items():
                exact = torch.equal(expected, result.pop("records").view(torch.int32))
                cases[active][label] = dict(**result, exact=exact, median_ms=median(raw[label]), raw_ms=raw[label])
                print(active, label, cases[active][label]["exact"], cases[active][label]["median_ms"], flush=True)
    Path("draft-lm-head-greedy-fusion.json").write_text(json.dumps(
        dict(complete=True, card=card, vocab=VOCAB, hidden=HIDDEN, rows=ROWS, cases=cases, errors=errors),
        indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
