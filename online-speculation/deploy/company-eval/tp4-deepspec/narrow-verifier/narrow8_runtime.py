"""Compile and execute the native 4K, eight-request M64 verifier."""

from time import monotonic_ns

import numpy as np
import torch

from ..tp4_attention import PAGES, ROTARY
from ..tp4_service import BF16, CONV_ARENA, FP32, INT32, KV, PACK, RANKS, RECURRENT_ARENA, VOCAB, WEIGHT_SPEC
from .metadata import PackedInputs
from .narrow8_abi import CHUNK, LANES, LOGITS_STUB_COLUMNS, MASK_COLS, ROWS
from .paired_verify import arena_specs
from .state_transfer_eight import seed_routes


INPUTS = (((ROWS,), INT32), ((ROWS, ROTARY), BF16), ((ROWS, ROTARY), BF16),
          ((ROWS, MASK_COLS), FP32), ((LANES, PAGES), INT32))
LOGITS = ((LANES, CHUNK, LOGITS_STUB_COLUMNS), BF16)
CANDIDATES = ((LANES, CHUNK, PACK), FP32)


def compile_narrow_target(config):
    from .narrow8_gdn import CHECKPOINT_SLOTS_PER_BANK
    from .narrow8_target import narrow8_target_forward
    from .panel_ffn import weight_shape

    def metas(specs):
        return tuple(torch.empty((RANKS, *shape), dtype=dtype, device="meta") for shape, dtype in specs)

    ids, *metadata = metas(INPUTS)
    weights = metas((weight_shape(name, shape), dtype) for name, shape, dtype in WEIGHT_SPEC)
    checkpoint = arena_specs(CHECKPOINT_SLOTS_PER_BANK)
    state = metas((*checkpoint, *checkpoint, CONV_ARENA, RECURRENT_ARENA, KV, KV, LOGITS, CANDIDATES))
    offsets = (127, 128, 255, 256, 383, 384, 4088, 4095)
    widths = (8, 7, 4, 6, 8, 2, 3, 1)
    slots = (7, 1, 6, 2, 5, 3, 4, 0)
    return narrow8_target_forward.compile(
        ids, *weights, *metadata, *state, *offsets, *widths, *slots, *widths,
        16, True, True, True, False, True, config=config,
    )


class NarrowTarget:
    def __init__(self):
        # Device workers inherit staged host inputs when they start.
        self.inputs = tuple(torch.empty((RANKS, *shape), dtype=dtype).share_memory_()
                            for shape, dtype in INPUTS)
        shape, dtype = CANDIDATES
        self.candidates = torch.empty((RANKS, *shape), dtype=dtype).share_memory_()
        self.rows = self.candidates.numpy().transpose(1, 2, 0, 3)

    def load_workspace(self, runner):
        self.writer = PackedInputs(self.inputs, runner.rope, chunk=CHUNK)
        self.logits = runner._zeros(*LOGITS)

    def verify(self, provider, runtime, lanes, targets, tables, live_count):
        from .runtime import NonFiniteShortlist

        start = monotonic_ns()
        positions = tuple(target.position for target in targets)
        widths = tuple(target.width for target in targets)
        tokens = [(target.anchor, *target.drafts) for target in targets]
        self.writer.write(positions, tokens, tables, causal=True)
        self.rows[..., 2].fill(77)
        ids, *metadata = self.inputs
        runner = runtime.runner
        runner._run_forward(
            "orthrus-verify-8x8-m64", tuple(lane.slot for lane in lanes), provider.graphs.target,
            ids, *provider.forward_weights(runner.weights), *metadata, *provider.banks[0], *provider.banks[1],
            runner.conv_arena, runner.recurrence_arena, runner.key_pool, runner.value_pool,
            self.logits, self.candidates, *positions, *widths,
            *seed_routes(tuple(target.state_slot for target in targets)), *widths,
            config=runner.wide_runtime_config,
        )
        provider.target_dispatches += 1
        live_widths = widths[:live_count]
        lane, row = np.nonzero(np.arange(CHUNK) < np.asarray(live_widths)[:, None])
        entries = self.rows[lane, row]
        if np.any(entries[..., 2] != 0):
            raise NonFiniteShortlist("M64 shortlist contains a non-finite or unwritten row")
        rank = entries[..., 0].argmax(axis=1)
        greedy = (rank * VOCAB + entries[np.arange(len(rank)), rank, 1].astype(np.int64)).tolist()
        selected = []
        offset = 0
        for width in live_widths:
            selected.append(greedy[offset:offset + width])
            offset += width
        accepted = [next((i for i, proposal in enumerate(target.drafts) if proposal != answer[i]),
                         len(target.drafts))
                    for target, answer in zip(targets[:live_count], selected, strict=True)]
        return start, selected, accepted
