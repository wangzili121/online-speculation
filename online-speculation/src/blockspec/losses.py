"""Complete-vocabulary losses with detached teachers and FP32/BF16-safe accumulation."""

import torch


def divergence(student_logits, teacher_logits, kind="forward_kl"):
    """Per-position KL(teacher || student) or total variation at temperature one."""
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student/teacher logit shapes differ")
    dtype = torch.float64 if student_logits.dtype == torch.float64 else torch.float32
    log_q = student_logits.to(dtype).log_softmax(-1)
    log_p = teacher_logits.detach().to(dtype).log_softmax(-1)
    p = log_p.exp()
    if kind == "forward_kl":
        return (p * (log_p - log_q)).sum(-1)
    if kind == "tv":
        return .5 * (log_q.exp() - p).abs().sum(-1)
    raise ValueError(f"unknown distillation loss: {kind}")


def nemotron_lk_rows(student_logits, teacher_logits):
    """Top-200 union, T=3 KL/TV mixture and T=1 hard-label cross entropy."""
    student = student_logits.float()
    teacher = teacher_logits.detach().float()
    count = min(200, student.shape[-1])
    ids = torch.cat((teacher.topk(count).indices, student.detach().topk(count).indices), dim=-1)
    ids = ids.sort(dim=-1).values
    keep = torch.ones_like(ids, dtype=torch.bool)
    keep[..., 1:] = ids[..., 1:] != ids[..., :-1]
    draft = student.gather(-1, ids).masked_fill(~keep, -torch.inf)
    target = teacher.gather(-1, ids).masked_fill(~keep, -torch.inf)
    log_p = (target / 3).log_softmax(-1)
    log_q = (draft / 3).log_softmax(-1)
    p, q = log_p.exp(), log_q.exp()
    kl = (p * (log_p.masked_fill(~keep, 0) - log_q.masked_fill(~keep, 0))).sum(-1)
    tv = 0.5 * (p - q).abs().sum(-1)
    mix = (-0.5 * torch.minimum(p, q).sum(-1).detach()).exp()
    target_ids = teacher.argmax(-1, keepdim=True)
    ce = -draft.log_softmax(-1).masked_fill(~(keep & (ids == target_ids)), 0).sum(-1)
    return torch.lerp(tv, kl, mix) + ce
