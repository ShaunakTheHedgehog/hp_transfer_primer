"""The built model and optimizer must match Table 1 (hptp.param_tables), and an independent re-implementation of
the authors' reference code (EleutherAI/nanoGPT-mup @ completep) must agree except for documented deviations."""
import math

import pytest
import torch

from hptp import param_tables as pt
from hptp.models.prelN_gpt import PreLNGPT
from hptp.optim.groups import make_adamw

ETA, EPS, LAM, SIG = 2.0 ** -8, 1e-16, 0.1, 0.02


# ---------------------------------------------------------------- 1. hand-written Table 1 values
@pytest.mark.parametrize("scheme,alpha,width,depth", [
    ("sp", 0.0, False, False), ("mup", 0.0, True, False), ("alpha05", 0.5, True, True),
    ("completep", 1.0, True, True)])
def test_table_values(scheme, alpha, width, depth):
    mN, mL = 4.0, 8.0
    g = pt.group_settings(scheme, mN, mL, sigma=SIG, eta=ETA, eps=EPS, lam=LAM)
    wN = 1 / mN if width else 1.0
    dL = mL ** (alpha - 1) if depth else 1.0
    assert g["emb"]["init_std"] == pytest.approx(SIG)
    assert g["unemb"]["init_std"] == pytest.approx(SIG)
    assert g["hidden_w"]["init_std"] == pytest.approx(SIG * math.sqrt(wN))          # variance sigma^2 / m_N
    assert g["block_ln"]["init_std"] is None and g["hidden_b"]["init_std"] is None
    for grp in ("emb", "unemb", "lnf"):
        assert g[grp]["lr"] == pytest.approx(ETA)
        assert g[grp]["eps"] == pytest.approx(EPS * wN)
    assert g["hidden_w"]["lr"] == pytest.approx(ETA * wN * dL)
    assert g["hidden_b"]["lr"] == pytest.approx(ETA * dL)
    assert g["block_ln"]["lr"] == pytest.approx(ETA * dL)
    blk_eps = EPS * wN * (mL ** -alpha if depth else 1.0)
    for grp in ("hidden_w", "hidden_b", "block_ln"):
        assert g[grp]["eps"] == pytest.approx(blk_eps)
    assert g["hidden_w"]["wd"] == pytest.approx(LAM * (mN if width else 1.0))
    assert g["emb"]["wd"] == pytest.approx(LAM) and g["unemb"]["wd"] == pytest.approx(LAM)
    for grp in ("hidden_b", "block_ln", "lnf"):
        assert g[grp]["wd"] == 0.0
    f = pt.forward_multipliers(scheme, mN, mL)
    assert f["residual"] == pytest.approx(mL ** -alpha if depth else 1.0)
    assert f["unemb"] == pytest.approx(1 / mN if width else 1.0)


def test_completep_depth_lr_is_one():
    g = pt.group_settings("completep", 1.0, 64.0, sigma=SIG, eta=ETA, eps=EPS, lam=0)
    assert g["hidden_w"]["lr"] == ETA and g["block_ln"]["lr"] == ETA and g["hidden_b"]["lr"] == ETA


# ---------------------------------------------------------------- 2. built model + optimizer match the table
@pytest.mark.parametrize("scheme", pt.SCHEMES)
@pytest.mark.parametrize("N,L", [(32, 2), (64, 2), (32, 8), (64, 6)])
def test_model_and_optimizer_match_table(tiny_cfg, scheme, N, L):
    cfg = tiny_cfg(scheme, N, L)
    torch.manual_seed(0)
    m = PreLNGPT(cfg, seed=1)
    gs = pt.group_settings(scheme, cfg.m_N, cfg.m_L, sigma=SIG, eta=ETA, eps=EPS, lam=LAM)
    fm = pt.forward_multipliers(scheme, cfg.m_N, cfg.m_L)
    assert m.unemb_mult == pytest.approx(fm["unemb"])
    for b in m.blocks:
        assert b.resid_mult == pytest.approx(fm["residual"])
    for n, p in m.named_parameters():
        g = m.param_group_of(n)
        if g in ("emb", "hidden_w", "unemb"):
            assert p.std().item() == pytest.approx(gs[g]["init_std"], rel=0.1), n
            assert abs(p.mean().item()) < 0.2 * gs[g]["init_std"], n
        elif g in ("block_ln", "lnf"):
            assert torch.all(p == (1.0 if n.endswith("weight") else 0.0)), n
        else:
            assert torch.all(p == 0), n
    opt = make_adamw(m, eta=ETA, eps=EPS, lam=LAM)
    seen = 0
    for grp in opt.param_groups:
        s = gs[grp["name"]]
        assert grp["lr"] == pytest.approx(s["lr"]) and grp["eps"] == pytest.approx(s["eps"])
        assert grp["weight_decay"] == pytest.approx(s["wd"])
        assert grp["lr_mult"] == pytest.approx(s["lr"] / ETA)
        for n in grp["param_names"]:
            assert m.param_group_of(n) == grp["name"]
        seen += len(grp["params"])
    assert seen == len(list(m.parameters()))
    # group membership is what we expect
    names = {grp["name"]: grp["param_names"] for grp in opt.param_groups}
    assert names["emb"] == ["wte.weight"] and names["unemb"] == ["unemb.weight"]
    assert sorted(names["lnf"]) == ["ln_f.bias", "ln_f.weight"]
    assert all(n.split(".")[2] in ("qkv", "proj", "fc1", "fc2") and n.endswith("weight") for n in names["hidden_w"])
    assert all(n.endswith("bias") and n.split(".")[2] in ("qkv", "proj", "fc1", "fc2") for n in names["hidden_b"])
    assert len(names["hidden_w"]) == 4 * L and len(names["hidden_b"]) == 4 * L and len(names["block_ln"]) == 4 * L


def test_attention_scale_is_one_over_dhead(tiny_cfg):
    """All schemes use Q K^T / d_head (paper Sec. 3); checked against an explicit computation."""
    for scheme in pt.SCHEMES:
        m = PreLNGPT(tiny_cfg(scheme, 32, 2), seed=0).double()
        b = m.blocks[0]
        x = torch.randn(2, 8, 32, dtype=torch.float64)
        B, T, N = x.shape
        q, k, v = b.qkv(x).view(B, T, 3, b.n_head, b.d_head).permute(2, 0, 3, 1, 4)
        s = q @ k.transpose(-1, -2) / b.d_head + m.alibi[..., :T, :T].double()
        y = (s.softmax(-1) @ v).transpose(1, 2).reshape(B, T, N)
        assert torch.allclose(b.attention(x, m.alibi), b.proj(y), atol=1e-10)


# ---------------------------------------------------------------- 3. independent check vs the authors' code
def reference_nanogpt_mup(scheme, m_N, m_L, *, n_layer):
    """Re-implementation of the formulas in EleutherAI/nanoGPT-mup @ completep (model.py `_init_weights`,
    `configure_optimizers`, Block residual_scaling, forward output multiplier), in the configuration the paper's
    runs use: run.sh passes --mup_enabled=True for SP/µP, α=0.5 and α=1; depth_alpha_enabled for α runs.
    Returns per-group multipliers relative to (sigma, eta, eps, lambda)."""
    mup = scheme != "sp"
    depth = scheme in ("alpha05", "completep")
    alpha = {"alpha05": 0.5, "completep": 1.0}.get(scheme, 1.0)
    r = {}
    r["resid"] = 1 / (m_L ** alpha) if depth else 1.0
    r["out_mult"] = 1 / m_N if mup else 1.0
    r["attn_scale"] = "1/d" if mup else "1/sqrt(d)"
    r["hidden_init"] = 1 / math.sqrt(m_N) if mup else None        # SP path: c_attn/c_fc 1, c_proj 1/sqrt(2L)
    r["sp_cproj_init"] = None if mup else 1 / math.sqrt(2 * n_layer)
    if mup and depth:
        dl = m_L ** (alpha - 1)
        r["lr"] = dict(emb=1.0, block_ln=dl, hidden_w=dl / m_N, hidden_b=dl, lnf=1.0)
        r["wd"] = dict(emb=1.0, hidden_w=m_N, block_ln=0, hidden_b=0, lnf=0)
        r["eps"] = dict(emb=1 / m_N, lnf=1 / m_N, hidden_w=(1 / m_N) * m_L ** -alpha)
    elif mup:
        r["lr"] = dict(emb=1.0, block_ln=1.0, hidden_w=1 / m_N, hidden_b=1.0, lnf=1.0)
        r["wd"] = dict(emb=1.0, hidden_w=1.0, block_ln=0, hidden_b=0, lnf=0)     # NOTE: not scaled by m_N
        r["eps"] = dict(emb=1 / m_N, lnf=1 / m_N, hidden_w=1 / m_N)
    else:
        r["lr"] = dict(emb=1.0, block_ln=1.0, hidden_w=1.0, hidden_b=1.0, lnf=1.0)
        r["wd"] = dict(emb=1.0, hidden_w=1.0, block_ln=0, hidden_b=0, lnf=0)
        r["eps"] = dict(emb=1.0, lnf=1.0, hidden_w=1.0)
    return r


DEVIATIONS = {
    # (scheme, quantity, group): reason. Everything else must agree exactly.
    ("mup", "wd", "hidden_w"): "paper Table 1: λ·m_N; reference µP-only branch leaves λ unscaled",
    ("sp", "attn_scale", None): "paper: Q K^T / d_head for all schemes; reference SP path uses 1/sqrt(d)",
    ("sp", "hidden_init", None): "paper SP: σ for all hidden; reference SP path uses σ/sqrt(2L) for c_proj",
}


@pytest.mark.parametrize("scheme", pt.SCHEMES)
@pytest.mark.parametrize("m_N,m_L", [(1.0, 1.0), (1.0, 32.0), (4.0, 1.0), (2.0, 8.0)])
def test_agrees_with_reference_code(scheme, m_N, m_L):
    L = int(2 * m_L)
    ref = reference_nanogpt_mup(scheme, m_N, m_L, n_layer=L)
    ours = pt.group_settings(scheme, m_N, m_L, sigma=1.0, eta=1.0, eps=1.0, lam=1.0)
    fm = pt.forward_multipliers(scheme, m_N, m_L)
    assert fm["residual"] == pytest.approx(ref["resid"])
    assert fm["unemb"] == pytest.approx(ref["out_mult"])
    for grp, v in ref["lr"].items():
        assert ours[grp]["lr"] == pytest.approx(v), (grp, "lr")
    for grp, v in ref["wd"].items():
        if (scheme, "wd", grp) in DEVIATIONS:
            if m_N != 1.0:
                assert ours[grp]["wd"] != pytest.approx(v)
            assert ours[grp]["wd"] == pytest.approx(m_N)        # Table 1
            continue
        assert ours[grp]["wd"] == pytest.approx(v), (grp, "wd")
    for grp, v in ref["eps"].items():
        assert ours[grp]["eps"] == pytest.approx(v), (grp, "eps")
    if scheme != "sp":
        assert ours["hidden_w"]["init_std"] == pytest.approx(ref["hidden_init"])
    else:  # documented deviation: paper SP has no 1/sqrt(2L) out-proj factor
        assert ours["hidden_w"]["init_std"] == pytest.approx(1.0)


def test_sp_equals_mup_at_base_width():
    """Paper: 'In experiments where only m_N = 1, SP is equivalent to µP'."""
    for mL in (1.0, 4.0, 64.0):
        assert pt.group_settings("sp", 1.0, mL, sigma=SIG, eta=ETA, eps=EPS, lam=LAM) == \
            pt.group_settings("mup", 1.0, mL, sigma=SIG, eta=ETA, eps=EPS, lam=LAM)
        assert pt.forward_multipliers("sp", 1.0, mL) == pt.forward_multipliers("mup", 1.0, mL)


def test_render_markdown_runs():
    md = pt.render_markdown()
    assert "CompleteP" in md and "m_L^-1" in md
