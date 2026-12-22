"""Read native vLLM AR history once and evaluate three real draft input widths."""
import hashlib
import json
from pathlib import Path
from types import MethodType

import torch
from safetensors import safe_open
from blockspec.vllm_ascend.qwen38_weights import TensorParallel, from_native_model
from blockspec.vllm_ascend.qwen38_history import NativeHybridHistory
from draft_gdn import draft_gdn_forward


def split_tp2(value, name, rank):
    """Equal slicing of the TP2 native export, as in the validated Wave5 gate."""
    if name.endswith('_norm.weight') or name == 'norm.weight':
        return value
    if name in ('in_proj_qkv.weight', 'conv1d.weight'):
        return torch.cat([part.chunk(2, dim=0)[rank] for part in value.split((1024, 1024, 3072), dim=0)], dim=0)
    axis = 1 if name in ('o_proj.weight', 'out_proj.weight') else 0
    return value.chunk(2, dim=axis)[rank]


class WidthWorkerExtension:
    def width_probe_init(self, head_dir, tape, offsets):
        from vllm.distributed import get_tp_group

        runner = self.model_runner
        group = get_tp_group()
        tp = TensorParallel(group.device_group, group.ranks)
        path = Path(head_dir)
        manifest = json.loads((path / 'manifest.json').read_text())
        model_root = Path(runner.vllm_config.model_config.model)
        for field, name in [('base_config_sha256', 'config.json'), ('base_index_sha256', 'model.safetensors.index.json')]:
            if hashlib.sha256((model_root / name).read_bytes()).hexdigest() != manifest[field]:
                raise ValueError('Native head and target model identity differ')
        if (tp.size != 4 or manifest['block_size'] not in (16, 32) or manifest['tp_size'] not in (2, 4)
                or manifest['format'] != 'orthrus-qwen38-native-tp-v1'
                or manifest['hybrid_policy'] != 'orthrus_qwen35_reference'):
            raise ValueError('Expected a native TP2/TP4 K16/K32 Orthrus head')
        with torch.inference_mode(False), torch.no_grad():
            model = from_native_model(runner.model, runner.vllm_config.model_config.hf_text_config,
                                      tp=tp, block_size=16, mask_token_id=manifest['mask_token_id'],
                                      training_gdn_backend='torch')
            params = {name: p for name, p in model.named_parameters() if '.attention.draft.' in name}
            source_rank = tp.rank // 2 if manifest['tp_size'] == 2 else tp.rank
            with safe_open(str(path / f'rank{source_rank}.safetensors'), framework='pt', device='cpu') as source:
                if set(source.keys()) != set(params):
                    raise ValueError('Native head parameter inventory differs from the reference model')
                for name, param in params.items():
                    value = source.get_tensor(name)
                    if manifest['tp_size'] == 2:
                        value = split_tp2(value, name.split('.draft.')[1], tp.rank % 2)
                    if value.shape != param.shape or value.dtype != param.dtype:
                        raise ValueError(f'Native head shape or dtype mismatch: {name}')
                    param.copy_(value)
                    del value
        for layer in model.layers:
            if layer.kind == 'linear_attention':
                layer.attention.draft.forward = MethodType(draft_gdn_forward, layer.attention.draft)
        reader = NativeHybridHistory(runner.model, runner, model.layer_types)
        original_build, original_sample = runner._build_attention_metadata, runner._sample
        counters = dict(rank=tp.rank, anchors=0, readonly_checks=0, tp=tp.size, tensors=len(params))
        seen = set()
        offsets = set(offsets)

        def build(*args, **kwargs):
            result = original_build(*args, **kwargs)
            if runner.input_batch.num_reqs == 1:
                metadata = result[0] if isinstance(result, tuple) else result
                reader.capture(metadata, runner.input_batch.req_ids[0])
            return result

        def sample(logits, spec_decode_metadata):
            output = original_sample(logits, spec_decode_metadata)
            if not self._width_probe_enabled or runner.input_batch.num_reqs != 1:
                return output
            if spec_decode_metadata is not None:
                raise ValueError('Teacher must be unmodified greedy AR')
            request = runner.input_batch.req_ids[0]
            name = next(name for kind, _, name in reader.layers if kind == 'full_attention')
            position = int(reader.metadata[name].seq_lens_list[0])
            generated = position - int(runner.input_batch.num_prompt_tokens[0])
            if generated not in offsets or (request, position) in seen:
                return output
            sampled = output.sampled_token_ids[0, :1].clone()
            tp.broadcast(sampled)
            anchor = int(sampled[0])
            if anchor < 0:
                return output
            seen.add((request, position))
            with torch.inference_mode(False), torch.no_grad():
                history = reader.read(request, position, sampled_count=1, draft_count=0)
                original = output.sampled_token_ids.clone()
                candidates, confidences = {}, None
                for width in (16, 8, 4):
                    tokens = torch.full((1, width), manifest['mask_token_id'], device=model.embedding.weight.device,
                                        dtype=torch.long)
                    tokens[0, 0] = anchor
                    draft = model(tokens, view='draft', cache=history)
                    if draft.logits.shape[:2] != (1, width):
                        raise ValueError('Draft did not execute the requested physical input length')
                    rows = draft.logits[0, :-1]
                    ids = rows.argmax(-1)
                    tp.broadcast(ids)
                    if tp.rank == 0:
                        candidates[str(width)] = ids.cpu().tolist()
                        if width == 16:
                            fp32 = rows.float()
                            top = fp32.gather(-1, ids[:, None]).squeeze(-1)
                            confidences = (top - fp32.logsumexp(-1)).exp().cpu().tolist()
                    del draft, rows, ids
                # The same target history is reused by all three independent forwards;
                # once per prompt verify all committed target tensors remain identical.
                if generated == min(offsets):
                    after = reader.read(request, position, sampled_count=1, draft_count=0)
                    if not all(torch.equal(a, b) for left, right in zip(history, after, strict=True)
                               for a, b in zip(left, right, strict=True)):
                        raise RuntimeError('Draft forward mutated the committed teacher state')
                    counters['readonly_checks'] += 1
                if not torch.equal(original, output.sampled_token_ids):
                    raise RuntimeError('Draft forward mutated teacher output')
            counters['anchors'] += 1
            if tp.rank == 0:
                with open(tape, 'a') as stream:
                    stream.write(json.dumps(dict(position=position, anchor=anchor, candidates=candidates,
                                                 confidence=confidences)) + '\n')
            return output

        runner._build_attention_metadata, runner._sample = build, sample
        self._width_probe_enabled = False
        self._width_probe_counters = counters
        return dict(counters)

    def width_probe_enable(self, enabled):
        self._width_probe_enabled = bool(enabled)
        return self._width_probe_enabled

    def width_probe_stats(self):
        return dict(self._width_probe_counters)
