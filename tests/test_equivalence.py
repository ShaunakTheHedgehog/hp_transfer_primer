"""At the base size (m_N = m_L = 1) every scheme is the same model and must train identically."""
import torch

from hptp import param_tables as pt
from hptp.models.prelN_gpt import PreLNGPT
from hptp.optim.groups import make_adamw


def _train(cfg, steps=3, seed=0):
    torch.manual_seed(123)
    m = PreLNGPT(cfg, seed=seed).double()
    opt = make_adamw(m, eta=1e-2, eps=1e-8, lam=0.05, fused=False)
    g = torch.Generator().manual_seed(7)
    losses = []
    for _ in range(steps):
        x = torch.randint(0, cfg.vocab_size, (4, cfg.seq_len + 1), generator=g)
        _, loss = m(x[:, :-1], x[:, 1:])
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())
    return losses, {n: p.detach().clone() for n, p in m.named_parameters()}


def test_all_schemes_identical_at_base(tiny_cfg):
    ref_l, ref_p = _train(tiny_cfg("sp", 32, 2))
    for s in pt.SCHEMES[1:]:
        l, p = _train(tiny_cfg(s, 32, 2))
        assert l == ref_l, s
        assert all(torch.equal(p[n], ref_p[n]) for n in ref_p), s


def test_schemes_differ_off_base(tiny_cfg):
    l_mup, _ = _train(tiny_cfg("mup", 32, 8))
    l_cp, _ = _train(tiny_cfg("completep", 32, 8))
    assert l_mup[0] != l_cp[0]          # different residual multiplier -> different forward pass at init
    l_sp, _ = _train(tiny_cfg("sp", 64, 2))
    l_mup2, _ = _train(tiny_cfg("mup", 64, 2))
    assert l_sp != l_mup2               # width rules differ off base width
