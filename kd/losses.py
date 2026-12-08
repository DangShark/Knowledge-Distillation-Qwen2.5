"""Token-level distillation losses over the full vocabulary.

Teacher and student share the Qwen2.5 tokenizer, so no vocabulary alignment or top-K
truncation is needed. Their lm_head sizes differ only by padding rows (7B: 152064,
0.5B: 151936, real tokens: 151665), so logits are cut to the real vocabulary first.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def per_token_divergence(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    kind: str = "rkl",
    beta: float = 0.5,
    temperature: float = 1.0,
) -> torch.Tensor:
    """s_logits, t_logits: [N, V]. Returns [N] divergences (in nats).

    fkl: KL(teacher || student)  - mean-seeking, the classic Hinton KD.
    rkl: KL(student || teacher)  - mode-seeking; the usual choice for on-policy KD.
    jsd: beta * KL(T || M) + (1 - beta) * KL(S || M), M = beta * T + (1 - beta) * S
         (generalized JSD as in GKD; beta = 0.5 is the symmetric JSD).
    """
    s = F.log_softmax(s_logits.float() / temperature, dim=-1)
    t = F.log_softmax(t_logits.float() / temperature, dim=-1)
    if kind == "fkl":
        return (t.exp() * (t - s)).sum(-1)
    if kind == "rkl":
        return (s.exp() * (s - t)).sum(-1)
    if kind == "jsd":
        if not 0.0 < beta < 1.0:
            raise ValueError("jsd needs 0 < beta < 1; use fkl / rkl for the end points")
        m = torch.logsumexp(torch.stack([t + math.log(beta), s + math.log(1 - beta)]), dim=0)
        return beta * (t.exp() * (t - m)).sum(-1) + (1 - beta) * (s.exp() * (s - m)).sum(-1)
    raise ValueError(f"unknown divergence {kind!r}")


def distill_loss(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    vocab_size: int,
    kind: str = "rkl",
    beta: float = 0.5,
    temperature: float = 1.0,
    chunk: int = 1024,
) -> torch.Tensor:
    """Mean divergence over N selected positions ([N, V_s] vs [N, V_t]).

    Computed in chunks under activation checkpointing: the float32 softmax buffers for
    a whole batch would be N x 151665 x 4 bytes several times over.
    The usual T^2 factor keeps gradient scale comparable across temperatures.
    """
    s_logits = s_logits[:, :vocab_size]
    t_logits = t_logits[:, :vocab_size]
    n = s_logits.shape[0]
    if n == 0:
        return s_logits.sum() * 0.0

    def fn(s, t):
        return per_token_divergence(s, t, kind, beta, temperature).sum()

    total = s_logits.new_zeros((), dtype=torch.float32)
    for i in range(0, n, chunk):
        s_c, t_c = s_logits[i : i + chunk], t_logits[i : i + chunk]
        if s_c.requires_grad:
            total = total + checkpoint(fn, s_c, t_c, use_reentrant=False)
        else:
            total = total + fn(s_c, t_c)
    return total / n * (temperature**2)
