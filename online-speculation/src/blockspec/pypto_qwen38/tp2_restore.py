"""Restore verified Qwen3.8 state by request, layer, and GDN head."""

import pypto.language as pl

SLOTS = 32
LAYERS = 48
HEADS = 24
DIM = 128
HIDDEN = 5120
TAPS = 4


def make_restore_prefix_state(state_tile=64):
    """The caller supplies unique live slots with accepted counts 1–4 in the control span."""
    if type(state_tile) is not int or state_tile not in (32, 64, 128):
        raise ValueError("restore state tile must be 32, 64 or 128 rows")

    @pl.jit
    def restore_prefix_state(
        slot_ids: pl.Tensor[[SLOTS], pl.INT32],
        accepted_counts: pl.Tensor[[SLOTS], pl.INT32],
        conv_snapshots: pl.Tensor[[4, SLOTS, LAYERS, TAPS, HIDDEN], pl.BF16],
        recurrent_snapshots: pl.Tensor[[4, SLOTS, LAYERS, HEADS * DIM, DIM], pl.FP32],
        conv_states: pl.InOut[pl.Tensor[[SLOTS, LAYERS, TAPS, HIDDEN], pl.BF16]],
        recurrent_states: pl.InOut[pl.Tensor[[SLOTS, LAYERS, HEADS, DIM, DIM], pl.FP32]],
        entries: pl.Scalar[pl.INT32],
    ):
        conv_src = pl.reshape(conv_snapshots, [4 * SLOTS * LAYERS * TAPS, HIDDEN])
        conv_dst = pl.reshape(conv_states, [SLOTS * LAYERS * TAPS, HIDDEN])
        state_src = pl.reshape(recurrent_snapshots, [4 * SLOTS * LAYERS * HEADS * DIM, DIM])
        state_dst = pl.reshape(recurrent_states, [SLOTS * LAYERS * HEADS * DIM, DIM])
        with pl.spmd(64, name_hint="orthrus_restore_verified_prefix"):
            for task in pl.range(pl.tile.get_block_idx(), entries * LAYERS * HEADS, 64):
                entry = task // (LAYERS * HEADS)
                slot = pl.read(slot_ids, [entry])
                if slot >= 0:
                    step = pl.read(accepted_counts, [entry]) - 1
                    layer = task // HEADS % LAYERS
                    head = task % HEADS
                    history_layer = slot * LAYERS + layer
                    snapshot_layer = (step * SLOTS + slot) * LAYERS + layer
                    if head < HIDDEN // 256:
                        col = head * 256
                        conv_dst[history_layer * TAPS:history_layer * TAPS + TAPS, col:col + 256] = pl.slice(
                            conv_src, [TAPS, 256], [snapshot_layer * TAPS, col])
                    for part in pl.range(DIM // state_tile):
                        start = part * state_tile
                        src = (snapshot_layer * HEADS + head) * DIM + start
                        dst = (history_layer * HEADS + head) * DIM + start
                        state_dst[dst:dst + state_tile, 0:DIM] = pl.slice(state_src, [state_tile, DIM], [src, 0])
        return conv_states, recurrent_states
    return restore_prefix_state


restore_prefix_state = make_restore_prefix_state()


@pl.jit.host
def restore_prefix_host(
    slot_ids: pl.Tensor, accepted_counts: pl.Tensor, conv_snapshots: pl.Tensor,
    recurrent_snapshots: pl.Tensor, conv_states: pl.InOut[pl.Tensor],
    recurrent_states: pl.InOut[pl.Tensor], entries: pl.Scalar[pl.INT32],
):
    for rank in pl.range(2):
        restore_prefix_state(slot_ids[rank], accepted_counts[rank], conv_snapshots[rank],
                             recurrent_snapshots[rank], conv_states[rank], recurrent_states[rank],
                             entries, device=rank)
