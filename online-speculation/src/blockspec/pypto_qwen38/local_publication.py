"""Rank-local device copy for the large contiguous Orthrus publication banks."""


def make_copy(shape):
    import pypto.language as pl

    rows, columns = shape
    tile_rows, tile_columns = 8, 1024
    tasks = rows // tile_rows * (columns // tile_columns)

    @pl.jit.inline
    def copy(source: pl.Tensor, target: pl.Out[pl.Tensor]):
        with pl.spmd(64, name_hint="orthrus_publish_rank_local"):
            for offset in pl.range(pl.tile.get_block_idx(), tasks, 64):
                row = offset // (columns // tile_columns) * tile_rows
                column = offset % (columns // tile_columns) * tile_columns
                value = pl.load(source, [row, column], [tile_rows, tile_columns])
                pl.store(value, [row, column], target)
        return target

    return copy


def compile_copy(shapes, config):
    import pypto.language as pl
    import torch
    from blockspec.pypto_qwen38.training_pipeline import bind

    functions = {"pl": pl}
    examples, declarations, names, calls, outputs = [], [], [], [], []
    for i, shape in enumerate(shapes):
        if shape[0] % 8 or shape[1] % 1024:
            raise ValueError("rank-local copy requires full tiles")
        functions[f"copy_{i}"] = make_copy(shape)
        examples.extend(torch.empty(shape, dtype=torch.bfloat16, device="meta") for _ in range(2))
        declarations.extend((f"s{i}: pl.Tensor", f"d{i}: pl.Out[pl.Tensor]"))
        names.extend((f"s{i}", f"d{i}"))
        calls.append(f"    d{i} = copy_{i}(s{i}, d{i})")
        outputs.append(f"d{i}")
    args = ", ".join(declarations)
    code = f"def local_publish_chip({args}):\n" + "\n".join(calls) + "\n    return " + ", ".join(outputs)
    code += f"\ndef local_publish_host({args}):\n    local_publish_chip({', '.join(names)}, device=0)\n"
    return bind(code, functions, "local_publish").compile(*examples, config=config)
