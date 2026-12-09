"""Fuse Adam, execution-bank rendering and unchanged candidate validation."""

def make_adam_render_check(layout, counts, clip_norm):
    import pypto.language as pl

    elements, tile = layout.elements, 4096
    panels = elements // tile
    entries = len(layout.table)

    @pl.jit.inline
    def update(master: pl.Tensor, gradient: pl.Tensor, first: pl.Tensor, second: pl.Tensor,
               next_master: pl.Out[pl.Tensor], next_first: pl.Out[pl.Tensor], next_second: pl.Out[pl.Tensor],
               table: pl.Tensor, execution: pl.Out[pl.Tensor], specials: pl.Out[pl.Tensor],
               sums: pl.Out[pl.Tensor], flags: pl.Out[pl.Tensor],
               rate: pl.Scalar[pl.FP32], correction1: pl.Scalar[pl.FP32], correction2: pl.Scalar[pl.FP32],
               clip: pl.Scalar[pl.FP32]):
        p = pl.reshape(master, [panels, tile])
        g = pl.reshape(gradient, [panels, tile])
        m = pl.reshape(first, [panels, tile])
        v = pl.reshape(second, [panels, tile])
        op = pl.reshape(next_master, [panels, tile])
        om = pl.reshape(next_first, [panels, tile])
        ov = pl.reshape(next_second, [panels, tile])
        bf = pl.reshape(execution, [panels, tile])
        with pl.spmd((panels + 7) // 8, name_hint="orthrus_adam_candidate_render"):
            base = pl.tile.get_block_idx() * 8
            for part in pl.range(8):
                row = base + part
                if row < panels:
                    grad = pl.mul(pl.slice(g, [1, tile], [row, 0]), clip)
                    mean = pl.add(pl.mul(pl.slice(m, [1, tile], [row, 0]), .9), pl.mul(grad, 1. - .9))
                    variance = pl.add(pl.mul(pl.slice(v, [1, tile], [row, 0]), .999),
                                      pl.mul(pl.mul(grad, grad), 1. - .999))
                    denominator = pl.add(pl.sqrt(pl.div(variance, correction2)), 1e-8)
                    delta = pl.div(pl.mul(mean, rate), pl.mul(denominator, correction1))
                    parameter = pl.sub(pl.slice(p, [1, tile], [row, 0]), delta)
                    op[row:row + 1, 0:tile] = parameter
                    om[row:row + 1, 0:tile] = mean
                    ov[row:row + 1, 0:tile] = variance
                    bf[row:row + 1, 0:tile] = pl.cast(parameter, pl.BF16, mode="rint")
                    block = pl.reshape(parameter, [8, tile // 8])
                    sums[row:row + 1, 0:8] = pl.reshape(pl.row_sum(pl.mul(block, block)), [1, 8])
                    finite = pl.cmp(pl.abs(block), 3.4028234663852886e38, cmp_type=3)
                    flags[row:row + 1, 0:8] = pl.reshape(pl.row_min(finite), [1, 8])
        with pl.spmd(entries, name_hint="orthrus_adam_render_fp32_parameters"):
            row = pl.tile.get_block_idx()
            offset = pl.read(table, [row, 0])
            target = pl.read(table, [row, 1])
            kind = pl.read(table, [row, 2])
            value = pl.slice(next_master, [1, 64], [0, offset])
            if kind == 1:
                value = pl.add(pl.cast(pl.cast(value, pl.BF16, mode="rint"), pl.FP32), 1.)
            specials[0:1, target:target + 64] = value
        return next_master, next_first, next_second, execution, specials, sums, flags


    from .training_flat import make_summary
    from .training_optimizer_programs import make_reduce
    from .training_pipeline import bind

    buffers = [f"{kind}{i}" for i in range(len(counts)) for kind in ("sums", "flags")]
    inputs = ["master", "gradient", "first", "second"]
    outputs = ["next_master", "next_first", "next_second", "execution", "specials"]
    numbers = ["rate", "correction1", "correction2", "clip"]
    arguments = inputs + ["table"] + outputs + buffers + ["summary"] + numbers
    parameters = [f"{name}: pl.Tensor" for name in inputs + ["table"]]
    parameters += [f"{name}: pl.Out[pl.Tensor]" for name in outputs + buffers + ["summary"]]
    parameters += [f"{name}: pl.Scalar[pl.FP32]" for name in numbers]
    update_inputs = [*inputs, *outputs[:3], "table", *outputs[3:], *buffers[:2], *numbers]
    signature, args = ", ".join(parameters), ", ".join(arguments)
    lines = [f"def candidate_chip({signature}):",
             f"    {', '.join(outputs + buffers[:2])} = update({', '.join(update_inputs)})"]
    functions = {"update": update, "finalize": make_summary(clip_norm, inline=True)}
    for i, rows in enumerate(counts[:-1], 1):
        functions[f"reduce_{i}"] = make_reduce(rows, inline=True)[0]
        lines.append(f"    sums{i}, flags{i} = reduce_{i}(sums{i-1}, flags{i-1}, sums{i}, flags{i})")
    last = len(counts) - 1
    lines.extend([f"    summary = finalize(sums{last}, flags{last}, summary)",
                  f"    return {', '.join(outputs)}, summary",
                  f"def candidate_host({signature}):",
                  f"    candidate_chip({args}, device=0)"])
    return bind("\n".join(lines) + "\n", functions, "candidate")
