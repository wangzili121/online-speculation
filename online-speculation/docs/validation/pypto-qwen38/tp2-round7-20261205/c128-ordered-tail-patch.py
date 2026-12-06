"""Keep C128 arithmetic and order short-tail exchanges at task boundaries."""

from pathlib import Path
import sys
from textwrap import indent

TAIL_SCAN = '''    single_tail = 0
    if request_count == 1:
        if sequence_tokens < GDN_PREFILL_CHUNK:
            single_tail = 1
    if single_tail == 1:
        # One partial tile. Close each producer task before the consumer reads
        # its workspace. Keep the existing FP32 Cube tiles and BF16 rounding.
        with pl.spmd(GDN_PREFILL_HEADS, name_hint="gdn_c128_tail_explain",
                     deps=[transform_done, causal_done]) as explained_done:
            tail_head = pl.tile.get_block_idx()
            tail_row = tail_head * GDN_HEAD_DIM
            tail_slot = pl.cast(pl.read(slots, [first_request]), pl.INDEX)
            tail_pool_row = ((tail_slot * 48 + layer) * GDN_PREFILL_HEADS + tail_head) * GDN_HEAD_DIM
            tail_state = pl.tile.load(state_rows, [tail_pool_row, 0], [128, 128],
                                 target_memory=pl.MemorySpace.Mat)
            tail_state_t = pl.tile.transpose_view(tail_state)
            tail_weight = pl.tile.load(weighted_kv, [tail_row, 0], [128, 128],
                                  target_memory=pl.MemorySpace.Mat)
            tail_query_weight = pl.tile.load(direct_query, [tail_row, 0], [128, 128],
                                        target_memory=pl.MemorySpace.Mat)
            tail_explained = pl.tile.matmul(tail_weight, tail_state_t)
            pl.tile.store(tail_explained, [tail_row, 0], explained_exchange)
            tail_direct = pl.tile.matmul(tail_query_weight, tail_state_t)
            pl.tile.store(tail_direct, [tail_row, 0], direct_exchange)

        with pl.spmd(GDN_PREFILL_HEADS * 2, name_hint="gdn_c128_tail_residual",
                     deps=[explained_done]) as residual_done:
            tail_block = pl.tile.get_block_idx()
            tail_row = tail_block // 2 * GDN_HEAD_DIM
            tail_column = tail_block % 2 * GDN_PREFILL_VALUE_TILE
            tail_value = pl.tile.load(weighted_kv, [tail_row, GDN_HEAD_DIM + tail_column], [128, 64],
                                 target_memory=pl.MemorySpace.Vec)
            tail_prediction = pl.tile.load(explained_exchange, [tail_row, tail_column], [128, 64],
                                      target_memory=pl.MemorySpace.Vec)
            tail_difference = pl.tile.sub(tail_value, tail_prediction)
            pl.tile.store(tail_difference, [tail_row, tail_column], residual_exchange)

        with pl.spmd(GDN_PREFILL_HEADS, name_hint="gdn_c128_tail_products",
                     deps=[residual_done]) as products_done:
            tail_head = pl.tile.get_block_idx()
            tail_row = tail_head * GDN_HEAD_DIM
            tail_residual = pl.tile.load(residual_exchange, [tail_row, 0], [128, 128],
                                    target_memory=pl.MemorySpace.Mat)
            tail_key_weight = pl.tile.load(end_key, [tail_row, 0], [128, 128],
                                      target_memory=pl.MemorySpace.Mat)
            tail_contribution = pl.tile.matmul(pl.tile.transpose_view(tail_residual), tail_key_weight)
            pl.tile.store(tail_contribution, [tail_row, 0], update_exchange)
            tail_causal = pl.tile.load(raw_gram, [tail_row, 0], [128, 128],
                                  target_memory=pl.MemorySpace.Mat)
            tail_local = pl.tile.matmul(tail_causal, tail_residual)
            pl.tile.store(tail_local, [tail_row, 0], local_exchange)

        with pl.spmd(GDN_PREFILL_HEADS * 2, name_hint="gdn_c128_tail_commit",
                     deps=[products_done]):
            tail_block = pl.tile.get_block_idx()
            tail_head = tail_block // 2
            tail_column = tail_block % 2 * GDN_PREFILL_VALUE_TILE
            tail_row = tail_head * GDN_HEAD_DIM
            tail_slot = pl.cast(pl.read(slots, [first_request]), pl.INDEX)
            tail_pool_row = ((tail_slot * 48 + layer) * GDN_PREFILL_HEADS + tail_head) * GDN_HEAD_DIM
            tail_carried = pl.tile.load(state_rows, [tail_pool_row + tail_column, 0], [64, 128],
                                   target_memory=pl.MemorySpace.Vec)
            tail_decay = pl.tile.load(state_decay, [tail_head, 0], [1, 128],
                                 target_memory=pl.MemorySpace.Vec)
            tail_contribution = pl.tile.load(update_exchange, [tail_row + tail_column, 0], [64, 128],
                                        target_memory=pl.MemorySpace.Vec)
            tail_updated = pl.tile.add(pl.col_expand_mul(tail_carried, tail_decay), tail_contribution)
            pl.tile.store(tail_updated, [tail_pool_row + tail_column, 0], state_rows)
            tail_direct = pl.tile.load(direct_exchange, [tail_row, tail_column], [128, 64],
                                  target_memory=pl.MemorySpace.Vec)
            tail_local = pl.tile.load(local_exchange, [tail_row, tail_column], [128, 64],
                                 target_memory=pl.MemorySpace.Vec)
            tail_result = pl.tile.cast(pl.tile.add(tail_direct, tail_local), pl.BF16, mode="rint")
            pl.tile.store(pl.set_validshape(tail_result, sequence_tokens, GDN_PREFILL_VALUE_TILE),
                          [offset, tail_head * GDN_HEAD_DIM + tail_column], out)
    else:
'''


def patch(path):
    source = path.read_text()
    begin = source.index("def delta_core_c128(")
    start = source.index("    with pl.spmd(GDN_PREFILL_HEADS, name_hint=\"gdn_c128_scan_v128\"", begin)
    end = source.index("\n    return out, states", start)
    source = source[:start] + TAIL_SCAN + indent(source[start:end], "    ") + source[end:]
    compile(source, str(path), "exec")
    path.write_text(source)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        patch(Path(name))
