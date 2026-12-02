"""Run clipping, Adam, and candidate validation in one device submission."""

import pypto.language as pl

from .training_flat import make_summary
from .training_optimizer_programs import make_reduce, make_stats
from .training_pipeline import bind


def _make_adam_render(layout):
    elements, tile = layout.elements, 4096
    rows = elements // tile
    specials_count = len(layout.table)

    @pl.jit.inline
    def adam_render(
        master: pl.Tensor, gradient: pl.Tensor, first: pl.Tensor, second: pl.Tensor,
        next_master: pl.Out[pl.Tensor], next_first: pl.Out[pl.Tensor], next_second: pl.Out[pl.Tensor],
        table: pl.Tensor, execution: pl.Out[pl.Tensor], specials: pl.Out[pl.Tensor],
        sums: pl.Out[pl.Tensor], flags: pl.Out[pl.Tensor],
        rate: pl.Scalar[pl.FP32], correction1: pl.Scalar[pl.FP32], correction2: pl.Scalar[pl.FP32],
        clip_data: pl.Tensor,
    ):
        p = pl.reshape(master, [rows, tile])
        g = pl.reshape(gradient, [rows, tile])
        m = pl.reshape(first, [rows, tile])
        v = pl.reshape(second, [rows, tile])
        op = pl.reshape(next_master, [rows, tile])
        om = pl.reshape(next_first, [rows, tile])
        ov = pl.reshape(next_second, [rows, tile])
        ob = pl.reshape(execution, [rows, tile])
        with pl.spmd((rows + 7) // 8, name_hint="orthrus_adam_candidate_execution_and_stats"):
            base = pl.tile.get_block_idx() * 8
            clip = pl.read(clip_data, [1, 0])
            for part in pl.range(8):
                row = base + part
                if row < rows:
                    grad = pl.mul(pl.slice(g, [1, tile], [row, 0]), clip)
                    mean = pl.add(pl.mul(pl.slice(m, [1, tile], [row, 0]), .9), pl.mul(grad, 1. - .9))
                    variance = pl.add(pl.mul(pl.slice(v, [1, tile], [row, 0]), .999),
                                      pl.mul(pl.mul(grad, grad), 1. - .999))
                    denominator = pl.add(pl.sqrt(pl.div(variance, correction2)), 1e-8)
                    update = pl.div(pl.mul(mean, rate), pl.mul(denominator, correction1))
                    candidate = pl.sub(pl.slice(p, [1, tile], [row, 0]), update)
                    op[row:row + 1, 0:tile] = candidate
                    om[row:row + 1, 0:tile] = mean
                    ov[row:row + 1, 0:tile] = variance
                    ob[row:row + 1, 0:tile] = pl.cast(candidate, pl.BF16, mode="rint")
                    block = pl.reshape(candidate, [8, tile // 8])
                    squares = pl.reshape(pl.row_sum(pl.mul(block, block)), [1, 8])
                    finite = pl.cmp(pl.abs(block), 3.4028234663852886e38, cmp_type=3)
                    sums[row:row + 1, 0:8] = squares
                    flags[row:row + 1, 0:8] = pl.reshape(pl.row_min(finite), [1, 8])
        with pl.spmd(specials_count, name_hint="orthrus_pending_execution_norm"):
            row = pl.tile.get_block_idx()
            offset = pl.read(table, [row, 0])
            target = pl.read(table, [row, 1])
            kind = pl.read(table, [row, 2])
            value = pl.slice(next_master, [1, 64], [0, offset])
            if kind == 1:
                value = pl.add(pl.cast(pl.cast(value, pl.BF16, mode="rint"), pl.FP32), 1.)
            specials[0:1, target:target + 64] = value
        return next_master, next_first, next_second, execution, specials, sums, flags

    return adam_render


def make_device_adam(layout, counts, clip_norm):
    buffers = [f"{kind}{i}" for i in range(len(counts)) for kind in ("sums", "flags")]
    inputs = ("master", "gradient", "first", "second", "table")
    pending = ("next_master", "next_first", "next_second", "execution", "specials")
    outputs = (*pending, *buffers, "gradient_summary", "candidate_summary")
    scalars = ("rate", "correction1", "correction2")
    parameters = ", ".join([*(f"{name}: pl.Tensor" for name in inputs),
                            *(f"{name}: pl.Out[pl.Tensor]" for name in outputs),
                            *(f"{name}: pl.Scalar[pl.FP32]" for name in scalars)])
    functions = {"statistics": make_stats(layout.shape, inline=True)[0],
                 "candidate": _make_adam_render(layout),
                 "summarize": make_summary(clip_norm, inline=True)}
    reductions = []
    for index, count in enumerate(counts[:-1], 1):
        functions[f"reduce_{index}"] = make_reduce(count, inline=True)[0]
        reductions.append(f"    sums{index}, flags{index} = reduce_{index}("
                          f"sums{index - 1}, flags{index - 1}, sums{index}, flags{index})")
    last = len(counts) - 1
    body = [f"def step_chip({parameters}):",
            "    sums0, flags0 = statistics(gradient, sums0, flags0)",
            *reductions,
            f"    gradient_summary = summarize(sums{last}, flags{last}, gradient_summary)",
            ("    next_master, next_first, next_second, execution, specials, sums0, flags0 = "
             "candidate(master, gradient, first, second, next_master, next_first, next_second, "
             "table, execution, specials, sums0, flags0, rate, correction1, correction2, gradient_summary)"),
            *reductions,
            f"    candidate_summary = summarize(sums{last}, flags{last}, candidate_summary)",
            "    return " + ", ".join((*pending, "gradient_summary", "candidate_summary")),
            f"def step_host({parameters}):",
            "    step_chip(" + ", ".join((*inputs, *outputs, *scalars, "device=0")) + ")"]
    return bind("\n".join(body) + "\n", functions, "step")
