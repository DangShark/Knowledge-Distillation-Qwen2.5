import math

import torch
import torch.nn.functional as F

from kd.compare import mcnemar_exact
from kd.losses import distill_loss, per_token_divergence


def _rand(n=6, v=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, v, generator=g) * 3, torch.randn(n, v, generator=g) * 3


def test_zero_when_identical():
    s, _ = _rand()
    for kind in ("fkl", "rkl", "jsd"):
        assert per_token_divergence(s, s.clone(), kind).abs().max() < 1e-5


def test_fkl_rkl_match_torch_kl():
    s, t = _rand()
    ls, lt = F.log_softmax(s, -1), F.log_softmax(t, -1)
    fkl_ref = F.kl_div(ls, lt, log_target=True, reduction="none").sum(-1)  # KL(t || s)
    rkl_ref = F.kl_div(lt, ls, log_target=True, reduction="none").sum(-1)  # KL(s || t)
    assert torch.allclose(per_token_divergence(s, t, "fkl"), fkl_ref, atol=1e-5)
    assert torch.allclose(per_token_divergence(s, t, "rkl"), rkl_ref, atol=1e-5)


def test_jsd_symmetric_and_bounded():
    s, t = _rand()
    a = per_token_divergence(s, t, "jsd", beta=0.5)
    b = per_token_divergence(t, s, "jsd", beta=0.5)
    assert torch.allclose(a, b, atol=1e-5)
    assert (a >= -1e-6).all() and (a <= math.log(2) + 1e-6).all()


def test_distill_loss_cuts_padded_vocab_and_chunks():
    s, t = _rand(n=10, v=40)
    # teacher has extra padded rows with huge logits; they must be ignored
    t_pad = torch.cat([t, torch.full((10, 8), 50.0)], dim=-1)
    s_pad = torch.cat([s, torch.full((10, 3), -50.0)], dim=-1)
    ref = per_token_divergence(s, t, "rkl").mean()
    s_pad.requires_grad_(True)
    got = distill_loss(s_pad, t_pad, vocab_size=40, kind="rkl", chunk=3)
    assert torch.allclose(got, ref, atol=1e-5)
    got.backward()
    assert s_pad.grad[:, 40:].abs().max() == 0


def test_mcnemar():
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(5, 5) - 1.0) < 1e-12
    assert mcnemar_exact(10, 40) < 1e-4
