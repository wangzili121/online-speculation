"""Vocabulary projection and rank-local greedy selection for compact decode rows."""

import pypto.language as pl

VOCAB = 124160
MAX_VALUE = 3.3895313892515355e38
MIN_SCORE = -3.4028234663852886e38
MISSING = 2 * VOCAB


@pl.jit.inline(auto_scope=False)
def draft_greedy_m256(x: pl.Tensor, weight: pl.Tensor, valid: pl.Tensor,
                      decisions: pl.Tensor, rank: pl.Scalar[pl.INT32]):
    # Match the two M128 accumulators and K-axis reduction used by draft projection.
    best = pl.create_tensor([1024, 256], dtype=pl.FP32)
    ids = pl.create_tensor([1024, 256], dtype=pl.INT32)
    flags = pl.create_tensor([1024, 256], dtype=pl.FP32)
    blocks = pl.system.available_cluster_count()
    for worker in pl.spmd(blocks, name_hint="orth_draft_vocab_pair",
                          optimizations=[pl.cross_core_slot(slot_num=1)]):
        for panel in pl.range(worker, VOCAB // 128, blocks):
            column = panel * 128
            lo = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            hi = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            for k in pl.pipeline(0, 20, stage=2):
                coeff = pl.load(weight, [column, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                w = pl.tile.transpose_view(coeff)
                l = pl.load(x, [0, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                lo = pl.tile.matmul_acc(lo, l, w, init_cond=k == 0)
                h = pl.load(x, [128, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                hi = pl.tile.matmul_acc(hi, h, w, init_cond=k == 0)
            for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                lo_logits = pl.tile.cast(pl.aiv_shard(lo), pl.BF16, mode="rint")
                hi_logits = pl.tile.cast(pl.aiv_shard(hi), pl.BF16, mode="rint")
                for half in pl.unroll(2):
                    if half == 0:
                        logits, = pl.yield_(lo_logits)
                    else:
                        logits, = pl.yield_(hi_logits)
                    for band in pl.range(4):
                        first = half * 128 + lane * 64 + band * 16
                        bits = pl.tile.slice(logits, [16, 128], [band * 16, 0])
                        dot = pl.tile.cast(bits, pl.FP32)
                        ramp = pl.tile.col_expand(pl.tile.full([16, 128], dtype=pl.INT32, value=0),
                                                   pl.tile.arange(0, [1, 128], dtype=pl.INT32))
                        scratch = pl.create_tile([16, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                        is_finite = pl.tile.select(pl.tile.cmps(pl.tile.abs(dot), MAX_VALUE, cmp_type=3),
                                                   pl.tile.full([16, 128], dtype=pl.FP32, value=1.0), 0.0)
                        panel_finite = pl.tile.row_min(is_finite, scratch)
                        panel_score = pl.tile.row_max(dot, scratch)
                        target = pl.tile.row_expand_add(pl.tile.full([16, 128], dtype=pl.FP32, value=0.0),
                                                       panel_score)
                        tied = pl.tile.cmp(dot, target, cmp_type=0)
                        candidate_indices = pl.tile.select(tied, pl.tile.cast(ramp, pl.FP32), 248320.0)
                        panel_token = pl.tile.cast(pl.tile.row_min(candidate_indices, scratch), pl.INT32)
                        pl.tile.store(pl.tile.reshape(panel_score, [1, 16]), [panel, first], best)
                        pl.tile.store(pl.tile.reshape(panel_token, [1, 16]), [panel, first], ids)
                        pl.tile.store(pl.tile.reshape(panel_finite, [1, 16]), [panel, first], flags)
    for pad in pl.spmd(54, name_hint="orth_vocab_candidates_pad"):
        i = pad + VOCAB // 128
        best[i:i + 1, :] = pl.full([1, 256], dtype=pl.FP32, value=MIN_SCORE)
        ids[i:i + 1, :] = pl.full([1, 256], dtype=pl.INT32, value=MISSING)
        flags[i:i + 1, :] = pl.full([1, 256], dtype=pl.FP32, value=1.)
    score_groups = pl.create_tensor([8, 256], dtype=pl.FP32)
    id_groups = pl.create_tensor([8, 256], dtype=pl.INT32)
    flag_groups = pl.create_tensor([8, 256], dtype=pl.FP32)
    # Reduce across panels before packing the rank-local decision records.
    for task in pl.spmd(64, name_hint="orth_vocab_candidate_groups"):
        group = task // 8
        start_row = task % 8 * 32
        values = pl.load(best, [group * 128, start_row], [128, 32], target_memory=pl.MemorySpace.Vec)
        tokens = pl.load(ids, [group * 128, start_row], [128, 32], target_memory=pl.MemorySpace.Vec)
        finite = pl.load(flags, [group * 128, start_row], [128, 32], target_memory=pl.MemorySpace.Vec)
        scores = pl.tile.col_max(values)
        group_maxima = pl.tile.col_expand(values, scores)
        group_matches = pl.tile.cmp(values, group_maxima, cmp_type=0)
        panel_indices = pl.tile.reshape(pl.tile.arange(0, [1, 128], dtype=pl.INT32), [128, 1])
        group_tokens = pl.tile.row_expand_add(tokens, pl.tile.mul(panel_indices, 128))
        winners = pl.tile.col_min(pl.tile.select(group_matches, pl.cast(group_tokens, pl.FP32), 248320.0))
        pl.tile.store(scores, [group, start_row], score_groups)
        pl.tile.store(pl.cast(winners, pl.INT32), [group, start_row], id_groups)
        pl.tile.store(pl.tile.col_min(finite), [group, start_row], flag_groups)
    for worker in pl.spmd(64, name_hint="orth_vocab_pack_greedy"):
        for row in pl.range(worker, 256, 64):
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
                        global_token = pl.cast(token + rank * VOCAB, pl.INT32)
                        pl.write(record, [0, 0], pl.cast(global_token, pl.FP32))
                        # Use the winning panel's score to preserve signed zero.
                        pl.write(record, [0, 1], pl.read(best, [token // 128, row]))
                        pl.write(record, [0, 2], pl.cast(1., pl.FP32))
            decisions[row:row + 1, :] = record
