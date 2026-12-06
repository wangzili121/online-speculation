"""Clean-text random-anchor distillation for the hybrid Qwen draft."""

import torch

from ..feedback import Feedback


@torch.no_grad()
def offline_feedback(model, tokens, anchor, width=None, *, start_layer=0, mix_deep_feature=False):
    """Teacher-forced AR supplies all K-1 targets, unlike reached-only online feedback."""
    width = model.config.block_size if width is None else width
    if (type(width) is not int or not 2 <= width <= model.config.block_size
            or tokens.ndim != 2 or tokens.shape[0] != 1 or tokens.dtype != torch.long
            or type(anchor) is not int or not 0 <= anchor <= tokens.shape[1] - width
            or bool(((tokens < 0) | (tokens >= model.config.vocab_size)).any())):
        raise ValueError("one clean token sequence and an anchor with a complete block required")
    if start_layer and not anchor:
        raise ValueError("feature-conditioned training requires at least one historical token")
    history, feature = None, None
    if anchor:
        if start_layer:
            prefix = model(tokens[:, :anchor], logits_to_keep=1, capture_layer=start_layer)
            history, feature = prefix.cache, prefix.boundary.hidden[:, -1:]
            if mix_deep_feature:
                deep = prefix.hidden[:, -1:].float()
                feature = (feature.float() * 0.875 + deep * 0.125).to(feature.dtype)
        else:
            history = model(tokens[:, :anchor], logits_to_keep=1).cache
    clean = tokens[:, anchor:anchor + width]
    teacher = model(clean, cache=history).logits[0, :-1].detach()
    noisy = torch.full_like(clean, model.config.mask_token_id)
    noisy[:, 0] = clean[:, 0]
    boundary = (model.draft_boundary(noisy, history, start_layer=start_layer, target_feature=feature)
                if start_layer else model.draft_boundary(noisy, history))
    return Feedback(noisy, history, teacher, width - 1, boundary)


@torch.no_grad()
def offline_probe(model, tokens, anchor, candidates, width=None, *, start_layer=0, mix_deep_feature=False):
    """Measure teacher KL and actual greedy prefix acceptance at a fixed anchor."""
    from ..losses import divergence

    item = offline_feedback(model, tokens, anchor, width, start_layer=start_layer,
                            mix_deep_feature=mix_deep_feature)
    if not 1 <= candidates <= item.valid or (start_layer and candidates != item.valid):
        raise ValueError("probe candidates must fit the draft block")
    history = None if item.cache is None else item.cache[start_layer:]
    student = model.forward_suffix(item.boundary, cache=history, logit_range=(0, item.valid)).logits[0]
    loss = divergence(student, item.teacher_logits, "forward_kl").mean()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite validation KL")
    if candidates != item.valid:
        noisy = item.inputs[:, :candidates + 1]
        student = model(noisy, view="draft", cache=item.cache).logits[0, :candidates]
    proposed = student.argmax(-1)
    verify = torch.cat((item.inputs[:, :1], proposed[None, :-1]), dim=1)
    target = model(verify, cache=item.cache).logits[0].argmax(-1)
    accepted = (proposed == target).to(torch.int32).cumprod(0).sum()
    return {"kl": float(loss), "accepted_candidates": int(accepted)}
