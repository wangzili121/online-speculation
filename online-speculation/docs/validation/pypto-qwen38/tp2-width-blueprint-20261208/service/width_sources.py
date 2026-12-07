"""Keep all draft variants in the same resident benchmark worker."""

from dataclasses import replace
import json
import os

import torch

from serving.orthrus.kernels.draft import make_draft_program
from serving.orthrus.runner import BLOCK, DECAY_BANK, DRAFT_BANKS, HIDDEN, SUFFIX, TP_VOCAB
from serving.runtime import shared


WIDTHS = (8, 16, 32)
DATASETS = ("gsm8k", "humaneval", "mt-bench")
OUTPUT_LIMIT = 128


class DraftArms:
    """Retain one target, verifier, cache, and head across draft geometries."""

    def __init__(self, config, engine):
        self.runner = engine.runner
        self.scheduler = engine.scheduler
        self.settings = {
            width: replace(config, orthrus_block_size=width, speculative_tokens=width - 1,
                           orthrus_verify_rows=8 if width == 8 else 16)
            for width in WIDTHS
        }
        self.programs = {}
        self.inputs = {}
        self.outputs = {}
        runner = self.runner
        for field in ("valid", "decisions"):
            name = f"orthrus_1_{field}"
            tensor = runner._host_slabs[name]
            self.inputs.setdefault(32, {})[name] = tensor
            for width in (8, 16):
                self.inputs.setdefault(width, {})[name] = shared((2, 16, *tensor.shape[2:]), tensor.dtype)
                runner._host_slabs[f"bench_k{width}_{field}"] = self.inputs[width][name]
        self.compile_original = runner.compile_programs
        self.start_original = runner.start
        runner.compile_programs = self.compile
        runner.start = self.start

    def compile(self):
        runner = self.runner
        compiled = self.compile_original()
        self.programs[32, False] = runner.draft_programs[1]

        def meta(shape, dtype):
            return torch.empty((2, *shape), dtype=dtype, device="meta")

        banks = [meta(shape, torch.float32 if index == DECAY_BANK else getattr(torch, dtype))
                 for index, (_, shape, dtype) in enumerate(DRAFT_BANKS)]
        suffix = [meta(shape, dtype) for shape, dtype in SUFFIX]
        state = [meta(shape, dtype) for shape, dtype in runner.state_specs[:4]]
        for width in WIDTHS:
            physical_rows = max(16, width)
            inputs = [
                self.inputs[width].get(f"orthrus_1_{field}", tensor)
                for field, tensor in zip(
                    ("ids", "rows", "cos", "sin", "table", "bias", "valid", "decisions", "plan"),
                    runner._draft_inputs(1), strict=True,
                )
            ]
            ids, row_ids, cos, sin, table, bias, valid, decisions, plan = (
                torch.empty_like(value, device="meta") for value in inputs
            )
            for reuse in (False, True):
                if (width, reuse) in self.programs:
                    continue
                draft = make_draft_program(
                    pool_pages=runner.pool_blocks, batch_size=1, gdn_valid_rows=True,
                    physical_block_rows=physical_rows, context=runner.settings.max_model_len,
                    skip_padding_reduce=width == 8, stream_ffn_weights=width < 32,
                    fuse_draft_top1=width < 32, fuse_draft_m32_top1=width == 32,
                    reuse_streaming_scores=reuse,
                )
                program = draft.compile(
                    ids, row_ids, *banks, *suffix, *state, cos, sin, table, bias,
                    meta((BLOCK, HIDDEN), torch.bfloat16), meta((physical_rows, TP_VOCAB), torch.bfloat16),
                    valid, decisions, meta((BLOCK, HIDDEN), torch.bfloat16), -1, plan,
                    0, 64, width, 1, 70, width, 2, 76, width, 3, 82, width,
                    0, 1, 0, config=runner.runconfig,
                )
                self.programs[width, reuse] = program
                compiled.append(program)
        return compiled

    def start(self):
        self.start_original()
        runner = self.runner
        self.outputs[32] = runner.draft_output[1]
        hidden, _ = self.outputs[32]
        headroom = min(rank["headroom_bytes"] - rank["orthrus_extra_bytes"] for rank in runner.admission)
        extra_bytes = 32 * TP_VOCAB * torch.bfloat16.itemsize
        if headroom < extra_bytes:
            raise RuntimeError("Comparison logits exceed the memory budget")
        runner._orthrus_q16_next_norm = True
        runner._orthrus_q16_fuse_gdn_gate = os.getenv("BENCH_Q16_GDN") == "1"
        for width in (8, 16):
            self.outputs[width] = hidden, (runner._allocate((16, TP_VOCAB), torch.bfloat16),)

    def select(self, width, reuse):
        runner = self.runner
        if runner.requests or self.scheduler.active:
            raise RuntimeError("Switch the draft arm only between requests")
        runner.settings = self.settings[width]
        self.scheduler.speculative_tokens = width - 1
        runner.draft_rows[1] = 16 if width <= 16 else width
        runner._host_slabs.update(self.inputs[width])
        runner.draft_programs[1] = self.programs[width, reuse]
        runner.draft_output[1] = self.outputs[width]


def local_prompts(engine, data, per_dataset):
    prompts = {}
    for dataset in DATASETS:
        path = data / f"deepspec-{dataset}.jsonl"
        entries = []
        for line in path.read_text().splitlines():
            user = json.loads(line)["turns"][0]
            encoded = engine.tokenizer.apply_chat_template(
                [{"role": "user", "content": user}], tokenize=True,
                add_generation_prompt=True, enable_thinking=False,
            )
            ids = list(encoded if isinstance(encoded, list) else encoded["input_ids"])
            if len(ids) + OUTPUT_LIMIT <= engine.config.max_model_len:
                entries.append(ids)
            if len(entries) == per_dataset:
                break
        if len(entries) != per_dataset:
            raise RuntimeError(f"Insufficient matching requests for {dataset}")
        prompts[dataset] = entries
    return prompts
