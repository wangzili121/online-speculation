"""Orthrus 分页双向 Attention：历史和临时块直接搬入 L1，不生成连续 KV 副本。"""

from .attention import AttentionShape

CONTEXTS = (512, 1024)


def capacity_for(total):
    """覆盖有效历史和临时块的最小计算容量，不改变块内可见性。"""
    if type(total) is not int or not 1 <= total <= CONTEXTS[-1]:
        raise ValueError("attention length must be in [1, 1024]")
    return next(size for size in (128, 256, 512, 1024) if total <= size)


def _make_fixed_attention(shape, *, physical_pages, pool_layers, capacity, skip_full_history_zero):
    import pypto.language as pl

    K, HQ, HK, D = shape.block_size, shape.q_heads, shape.kv_heads, shape.head_dim
    M, C, PAGE = shape.query_tile, capacity, shape.page_size
    TABLE_COLUMNS = shape.context // PAGE
    # K32 整块 query 用较宽的 KV tile，减少 QK/PV 的跨核交接。
    SPAN = min(capacity, 256 if M == 32 else 128)
    PAGE_ROWS = min(PAGE, SPAN)
    ROWS = pool_layers * HK * physical_pages * PAGE
    SLOTS = 1 if M == 32 else 2

    @pl.jit.inline
    def gather(pool: pl.Tensor, block: pl.Tensor, zero: pl.Tensor, table: pl.Tensor,
               layer: pl.Scalar[pl.INT32], head: pl.Scalar[pl.INT32],
               past: pl.Scalar[pl.INT32], width: pl.Scalar[pl.INT32], start: pl.Scalar[pl.INT32]):
        local = pl.create_l1([SPAN, D], pl.BF16)
        if skip_full_history_zero:
            # A complete history span writes all L1 rows from cache pages below.
            # Partial spans still need a zero fill before copying history and the draft block.
            if start + SPAN > past:
                local = pl.gather_row(local, zero, [0, 0], [0, 0], [SPAN, D])
        else:
            local = pl.gather_row(local, zero, [0, 0], [0, 0], [SPAN, D])
        # 每次只搬同一物理页的有效连续行；末页尾部和 inactive MASK 行不读。
        for page in pl.range(SPAN // PAGE_ROWS):
            begin = start + page * PAGE_ROWS
            if begin < past:
                count = pl.min(PAGE_ROWS, past - begin)
                physical = pl.read(table, [begin // PAGE])
                source = ((layer * HK + head) * physical_pages + physical) * PAGE
                local = pl.gather_row(local, pool, [page * PAGE_ROWS, 0], [source, 0], [PAGE_ROWS, D],
                                      valid_shape=[count, D])
            lo = pl.max(begin, past)
            hi = pl.min(begin + PAGE_ROWS, past + width)
            if hi > lo:
                local = pl.gather_row(local, block, [lo - start, 0], [lo - past, head * D], [PAGE_ROWS, D],
                                      valid_shape=[hi - lo, D])
        return local

    @pl.jit.inline
    def scores(q: pl.Tensor, block: pl.Tensor, pool: pl.Tensor, zero: pl.Tensor,
               table: pl.Tensor, bias: pl.Tensor, layer: pl.Scalar[pl.INT32], head: pl.Scalar[pl.INT32],
               past: pl.Scalar[pl.INT32], width: pl.Scalar[pl.INT32], start: pl.Scalar[pl.INT32]):
        keys = gather(pool, block, zero, table, layer, head, past, width, start)
        product = pl.matmul(q, keys, b_trans=True, out_dtype=pl.FP32)
        rounded = pl.cast(product, pl.BF16, mode="rint")
        scaled = pl.cast(pl.mul(pl.cast(rounded, pl.FP32), D ** -.5), pl.BF16, mode="rint")
        result = pl.col_expand_add(pl.cast(scaled, pl.FP32), pl.slice(bias, [1, SPAN], [0, start]))
        return result

    @pl.jit.inline
    def pair(q: pl.Tensor, block: pl.Tensor, pool: pl.Tensor, zero: pl.Tensor,
             table: pl.Tensor, bias: pl.Tensor, layer: pl.Scalar[pl.INT32], head: pl.Scalar[pl.INT32],
             past: pl.Scalar[pl.INT32], width: pl.Scalar[pl.INT32], start: pl.Scalar[pl.INT32]):
        first = scores(q, block, pool, zero, table, bias, layer, head, past, width, start)
        second = scores(q, block, pool, zero, table, bias, layer, head, past, width, start + SPAN)
        return pl.concat(first, second)

    @pl.jit.inline
    def quad(q: pl.Tensor, block: pl.Tensor, pool: pl.Tensor, zero: pl.Tensor,
             table: pl.Tensor, bias: pl.Tensor, layer: pl.Scalar[pl.INT32], head: pl.Scalar[pl.INT32],
             past: pl.Scalar[pl.INT32], width: pl.Scalar[pl.INT32], start: pl.Scalar[pl.INT32]):
        first = pair(q, block, pool, zero, table, bias, layer, head, past, width, start)
        second = pair(q, block, pool, zero, table, bias, layer, head, past, width, start + 2 * SPAN)
        return pl.concat(first, second)

    @pl.jit.inline
    def octet(q: pl.Tensor, block: pl.Tensor, pool: pl.Tensor, zero: pl.Tensor,
              table: pl.Tensor, bias: pl.Tensor, layer: pl.Scalar[pl.INT32], head: pl.Scalar[pl.INT32],
              past: pl.Scalar[pl.INT32], width: pl.Scalar[pl.INT32], start: pl.Scalar[pl.INT32]):
        first = quad(q, block, pool, zero, table, bias, layer, head, past, width, start)
        second = quad(q, block, pool, zero, table, bias, layer, head, past, width, start + 4 * SPAN)
        return pl.concat(first, second)

    score_kernel = {1: scores, 2: pair, 4: quad, 8: octet}[C // SPAN]

    @pl.jit.inline
    def paged(query: pl.Tensor, key: pl.Tensor, value: pl.Tensor, gate: pl.Tensor,
              key_pool: pl.Tensor, value_pool: pl.Tensor, table: pl.Tensor[[TABLE_COLUMNS], pl.INT32], bias: pl.Tensor,
              output: pl.Tensor, past: pl.Scalar[pl.INT32], width: pl.Scalar[pl.INT32],
              layer: pl.Scalar[pl.INT32]):
        # 固定元素数的 view 使截短页表在编译期失败，而不是运行到第 5 页才越界。
        complete_table = pl.reshape(table, [TABLE_COLUMNS])
        key_flat = pl.reshape(key_pool, [ROWS, D])
        value_flat = pl.reshape(value_pool, [ROWS, D])
        zero = pl.create_tensor([SPAN, D], dtype=pl.BF16)
        with pl.spmd(1, name_hint="orthrus_l1_zero_source"):
            zero_row = pl.tile.get_block_idx() * SPAN
            zero[zero_row:zero_row + SPAN, 0:D] = pl.full([SPAN, D], dtype=pl.BF16, value=0.)
        with pl.spmd(HQ * (K // M), name_hint="orthrus_direct_paged_attention",
                     optimizations=[pl.cross_core_slot(slot_num=SLOTS)]):
            task = pl.tile.get_block_idx()
            head, row = task // (K // M), task % (K // M) * M
            kv = head // (HQ // HK)
            q = pl.slice(query, [M, D], [row, head * D])
            score = score_kernel(q, key, key_flat, zero, complete_table, bias, layer, kv, past, width, 0)
            exponential = pl.exp(pl.row_expand_sub(score, pl.row_max(score)))
            probability = pl.cast(pl.row_expand_div(exponential, pl.row_sum(exponential)), pl.BF16, mode="rint")
            total = pl.create_tensor([M, D], dtype=pl.FP32)
            # 先保持固定区间累加，避免跨 Cube/Vector 的条件输出携带状态。
            for part in pl.range(C // SPAN):
                start = part * SPAN
                values = gather(value_flat, value, zero, complete_table, layer, kv, past, width, start)
                p = pl.slice(probability, [M, SPAN], [0, start])
                total = pl.matmul_acc(total, p, values, init_cond=(part == 0))
            attended = pl.cast(total, pl.BF16, mode="rint")
            raw_gate = pl.cast(pl.slice(gate, [M, D], [row, head * D]), pl.FP32)
            sigmoid = pl.cast(pl.recip(pl.add(pl.exp(pl.neg(raw_gate)), 1.)), pl.BF16, mode="rint")
            output[row:row + M, head * D:(head + 1) * D] = pl.cast(
                pl.mul(pl.cast(attended, pl.FP32), pl.cast(sigmoid, pl.FP32)), pl.BF16, mode="rint")
        return output

    @pl.jit
    def attention(query: pl.Tensor, key: pl.Tensor, value: pl.Tensor, gate: pl.Tensor,
                  key_pool: pl.Tensor, value_pool: pl.Tensor, table: pl.Tensor[[TABLE_COLUMNS], pl.INT32], bias: pl.Tensor,
                  output: pl.Out[pl.Tensor], past: pl.Scalar[pl.INT32], width: pl.Scalar[pl.INT32],
                  layer: pl.Scalar[pl.INT32]):
        return paged(query, key, value, gate, key_pool, value_pool, table, bias, output, past, width, layer)

    @pl.jit.host
    def entry(query: pl.Tensor, key: pl.Tensor, value: pl.Tensor, gate: pl.Tensor,
              key_pool: pl.Tensor, value_pool: pl.Tensor, table: pl.Tensor[[TABLE_COLUMNS], pl.INT32], bias: pl.Tensor,
              output: pl.Out[pl.Tensor], past: pl.Scalar[pl.INT32], width: pl.Scalar[pl.INT32],
              layer: pl.Scalar[pl.INT32]):
        attention(query, key, value, gate, key_pool, value_pool, table, bias, output, past, width, layer, device=0)

    return paged, entry


def make_paged_attention(shape=AttentionShape(), *, physical_pages=256, pool_layers=1, capacity=None,
                         skip_full_history_zero=False):
    """按有效历史与块长选择固定形状 kernel；控制流在编排层，不进入混合核。"""
    if shape.context not in CONTEXTS or shape.page_size not in {16, 128} or shape.query_tile not in {16, 32}:
        raise ValueError("paged attention requires context=512 or 1024, page_size=16 or 128 and query_tile=16 or 32")
    if shape.context == 1024 and shape.query_tile != 16:
        raise ValueError("1024 context requires query_tile=16 to bound vector storage")
    if any(type(n) is not int or n < 1 for n in (physical_pages, pool_layers)):
        raise ValueError("positive physical page and cache-layer counts required")
    def fixed(size):
        return _make_fixed_attention(shape, physical_pages=physical_pages, pool_layers=pool_layers,
                                     capacity=size, skip_full_history_zero=skip_full_history_zero)

    if capacity is not None:
        if type(capacity) is not int or capacity not in {64, 128, 256, 512, 1024} or capacity > shape.context:
            raise ValueError("capacity must be 64, 128, 256, 512 or 1024 within the context")
        return fixed(capacity)
    import pypto.language as pl
    TABLE_COLUMNS = shape.context // shape.page_size
    short, _ = fixed(128)
    medium, _ = fixed(256)
    long, _ = fixed(512)
    extended, _ = fixed(1024) if shape.context == 1024 else (long, None)

    @pl.jit.inline
    def paged(query: pl.Tensor, key: pl.Tensor, value: pl.Tensor, gate: pl.Tensor,
              key_pool: pl.Tensor, value_pool: pl.Tensor, table: pl.Tensor[[TABLE_COLUMNS], pl.INT32], bias: pl.Tensor,
              output: pl.Tensor, past: pl.Scalar[pl.INT32], width: pl.Scalar[pl.INT32],
              layer: pl.Scalar[pl.INT32]):
        if past + width <= 128:
            output = short(query, key, value, gate, key_pool, value_pool, table, bias, output, past, width, layer)
        elif past + width <= 256:
            output = medium(query, key, value, gate, key_pool, value_pool, table, bias, output, past, width, layer)
        elif past + width <= 512:
            output = long(query, key, value, gate, key_pool, value_pool, table, bias, output, past, width, layer)
        else:
            output = extended(query, key, value, gate, key_pool, value_pool, table, bias, output, past, width, layer)
        return output

    @pl.jit
    def attention(query: pl.Tensor, key: pl.Tensor, value: pl.Tensor, gate: pl.Tensor,
                  key_pool: pl.Tensor, value_pool: pl.Tensor, table: pl.Tensor[[TABLE_COLUMNS], pl.INT32], bias: pl.Tensor,
                  output: pl.Out[pl.Tensor], past: pl.Scalar[pl.INT32], width: pl.Scalar[pl.INT32],
                  layer: pl.Scalar[pl.INT32]):
        return paged(query, key, value, gate, key_pool, value_pool, table, bias, output, past, width, layer)

    @pl.jit.host
    def entry(query: pl.Tensor, key: pl.Tensor, value: pl.Tensor, gate: pl.Tensor,
              key_pool: pl.Tensor, value_pool: pl.Tensor, table: pl.Tensor[[TABLE_COLUMNS], pl.INT32], bias: pl.Tensor,
              output: pl.Out[pl.Tensor], past: pl.Scalar[pl.INT32], width: pl.Scalar[pl.INT32],
              layer: pl.Scalar[pl.INT32]):
        attention(query, key, value, gate, key_pool, value_pool, table, bias, output, past, width, layer, device=0)

    return paged, entry
