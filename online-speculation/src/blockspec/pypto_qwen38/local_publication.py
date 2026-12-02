"""Rank-local device copy for the large contiguous Orthrus publication banks."""


def make_copy(shape, tile_rows=8):
    import pypto.language as pl

    rows, columns = shape
    tile_columns = 1024
    tasks = rows // tile_rows * (columns // tile_columns)
    blocks = min(64, tasks)

    @pl.jit.inline
    def copy(source: pl.Tensor, target: pl.Out[pl.Tensor]):
        with pl.spmd(blocks, name_hint="orthrus_publish_rank_local"):
            for offset in pl.range(pl.tile.get_block_idx(), tasks, blocks):
                row = offset // (columns // tile_columns) * tile_rows
                column = offset % (columns // tile_columns) * tile_columns
                value = pl.load(source, [row, column], [tile_rows, tile_columns])
                pl.store(value, [row, column], target)
        return target

    return copy


def compile_copy(shapes, config, *, tile_rows=8):
    import pypto.language as pl
    import torch
    from blockspec.pypto_qwen38.training_pipeline import bind

    if tile_rows not in (8, 16, 32, 64):
        raise ValueError("rank-local copy requires a supported tile height")
    functions = {"pl": pl}
    examples, declarations, names, calls, outputs = [], [], [], [], []
    for i, shape in enumerate(shapes):
        if shape[0] % tile_rows or shape[1] % 1024:
            raise ValueError("rank-local copy requires full tiles")
        functions[f"copy_{i}"] = make_copy(shape, tile_rows)
        examples.extend(torch.empty(shape, dtype=torch.bfloat16, device="meta") for _ in range(2))
        declarations.extend((f"s{i}: pl.Tensor", f"d{i}: pl.Out[pl.Tensor]"))
        names.extend((f"s{i}", f"d{i}"))
        calls.append(f"    d{i} = copy_{i}(s{i}, d{i})")
        outputs.append(f"d{i}")
    args = ", ".join(declarations)
    prefix = "local_publish" if tile_rows == 8 else f"local_publish_{tile_rows}"
    code = f"def {prefix}_chip({args}):\n" + "\n".join(calls) + "\n    return " + ", ".join(outputs)
    code += f"\ndef {prefix}_host({args}):\n    {prefix}_chip({', '.join(names)}, device=0)\n"
    return bind(code, functions, prefix).compile(*examples, config=config)
