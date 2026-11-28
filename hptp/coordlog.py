"""Coordinate diagnostics shared by training runs (in-run logging) and the short coordinate-check gates.

Probe: a fixed batch of validation tokens plus reference activations of the model *at initialization*
(recomputed from the seed, so it also works after a resume). `Probe.measure(model, opt)` returns

    summary  one dict:  rms_h, rms_dh, fro_dh       final residual stream h_L (before the final LN) and its
                                                    change since init (fro_dh is Fig. 7's quantity on the probe)
                        rms_logits, rms_dlogits     on the first probe sequence (keeps memory small)
                        rms_dattn_mean, rms_dmlp_mean   per-block branch change, averaged over blocks
                        attn_logit_rms_mean, attn_logit_max   q.k/d_head before ALiBi, over layers
                        upd_rms_<group>, eps_frac_<group>     RMS of the AdamW step m_hat/(sqrt(v_hat)+eps)
                                                    (= update / group LR, without weight decay) and the
                                                    fraction of entries where eps > sqrt(v_hat)
    blocks   one dict per block: rms_attn, rms_mlp (branch outputs before the m_L^-alpha multiplier),
             rms_dattn, rms_dmlp (their change since init), attn_logit_rms, attn_logit_max

`block_probe(blocks_old, blocks_new, model_old, x)` measures, for every block l, Desideratum 2 in its exact
form (block l's own update applied to a fixed input; notes/suite03_completep.md Sec. 2.3) and the laziness
ratio of Eq. 4 (true change vs its linearization, via a JVP with an explicit-softmax attention).
"""
from __future__ import annotations

import contextlib
import copy

import torch

from hptp.models.prelN_gpt import PreLNGPT, alibi_bias


def _rec():
    return dict(attn=[], mlp=[], attn_logit_rms=[], attn_logit_max=[])


def _rms(z):
    return z.pow(2).mean().sqrt().item()


class Probe:
    def __init__(self, model_cfg, seed, x_probe: torch.Tensor, *, device, param_dtype=torch.float32,
                 autocast=contextlib.nullcontext):
        self.x = x_probe
        self.autocast = autocast
        with torch.random.fork_rng(devices=[]):     # nn.Linear's default init draws from the global RNG
            init = PreLNGPT(model_cfg, seed=seed).to(device=device, dtype=param_dtype)
        init.eval()
        self.ref = self._acts(init)
        del init

    @torch.no_grad()
    def _acts(self, model):
        rec = _rec()
        with self.autocast():
            logits, h = model(self.x, return_hidden=True, record=rec)
        return dict(h=h.float(), logits=logits[:1].float(), rec=rec)

    @torch.no_grad()
    def measure(self, model, opt=None):
        was_training = model.training
        model.eval()
        a = self._acts(model)
        model.train(was_training)
        r = self.ref
        dh = a["h"] - r["h"]
        blocks = []
        for i in range(len(a["rec"]["attn"])):
            blocks.append(dict(block=i,
                               rms_attn=_rms(a["rec"]["attn"][i]), rms_mlp=_rms(a["rec"]["mlp"][i]),
                               rms_dattn=_rms(a["rec"]["attn"][i] - r["rec"]["attn"][i]),
                               rms_dmlp=_rms(a["rec"]["mlp"][i] - r["rec"]["mlp"][i]),
                               attn_logit_rms=a["rec"]["attn_logit_rms"][i],
                               attn_logit_max=a["rec"]["attn_logit_max"][i]))
        nb = max(len(blocks), 1)
        s = dict(rms_h=_rms(a["h"]), rms_dh=_rms(dh), fro_dh=dh.pow(2).sum().sqrt().item(),
                 rms_logits=_rms(a["logits"]), rms_dlogits=_rms(a["logits"] - r["logits"]),
                 rms_dattn_mean=sum(b["rms_dattn"] for b in blocks) / nb,
                 rms_dmlp_mean=sum(b["rms_dmlp"] for b in blocks) / nb,
                 attn_logit_rms_mean=sum(b["attn_logit_rms"] for b in blocks) / nb,
                 attn_logit_max=max((b["attn_logit_max"] for b in blocks), default=float("nan")))
        if opt is not None:
            s.update(adam_stats(opt))
        return s, blocks


@torch.no_grad()
def adam_stats(opt) -> dict:
    out = {}
    for g in opt.param_groups:
        b1, b2 = g["betas"]
        eps = g["eps"]
        sq, n, n_eps = 0.0, 0, 0
        for p in g["params"]:
            st = opt.state.get(p)
            if not st or "exp_avg" not in st:
                continue
            t = float(st["step"])
            m_hat = st["exp_avg"].float() / (1 - b1 ** t)
            v_hat = st["exp_avg_sq"].float() / (1 - b2 ** t)
            den = v_hat.sqrt()
            u = m_hat / (den + eps)
            sq += u.pow(2).sum().item()
            n_eps += (den < eps).sum().item()
            n += u.numel()
        name = g.get("name", "g")
        out[f"upd_rms_{name}"] = (sq / n) ** 0.5 if n else float("nan")
        out[f"eps_frac_{name}"] = n_eps / n if n else float("nan")
    return out


def _block_inputs(model, x, dtype):
    """Inputs h^l of every block for token batch x (no grad)."""
    ins = []
    hooks = [b.register_forward_pre_hook(lambda m, args: ins.append(args[0].detach().to(dtype)))
             for b in model.blocks]
    try:
        with torch.no_grad():
            model(x)
    finally:
        for hk in hooks:
            hk.remove()
    return ins


def block_probe(model_old, model_new, x) -> list[dict]:
    """Per block l, with the input h^l of the *old* model held fixed (fp32, or fp64 for an fp64 model;
    explicit-softmax attention):

        d2_rms    RMS( Block_l(h^l; theta_new) - Block_l(h^l; theta_old) )   (Desideratum 2: Theta(1/L))
        lin_rms   RMS of the linearized change  J_theta Block_l(h^l) . (theta_new - theta_old)
        lazy      || true change - linearized change || / || linearized change ||   (Eq. 4)
    """
    from torch.func import functional_call, jvp
    dtype = torch.float64 if next(model_old.parameters()).dtype == torch.float64 else torch.float32
    ins = _block_inputs(model_old, x, dtype)
    T = x.shape[1]
    cfg = model_old.cfg
    bias = alibi_bias(cfg.n_head, T, device=x.device, dtype=dtype)
    rows = []
    for li, (b_old, b_new) in enumerate(zip(model_old.blocks, model_new.blocks)):
        bo = copy.deepcopy(b_old).to(dtype)
        bn = copy.deepcopy(b_new).to(dtype)
        bo.attn_impl = bn.attn_impl = "math"
        h = ins[li]
        p_old = {k: v.detach() for k, v in bo.named_parameters()}
        p_new = {k: v.detach() for k, v in bn.named_parameters()}
        dp = {k: p_new[k] - p_old[k] for k in p_old}

        def f(p):
            return functional_call(bo, p, (h, bias)) - h       # branch contributions m_L^-a (attn + mlp)
        with torch.no_grad():
            out_old = f(p_old)
            out_new = f(p_new)
        _, lin = jvp(f, (p_old,), (dp,))
        true = (out_new - out_old)
        rows.append(dict(block=li, d2_rms=_rms(true), lin_rms=_rms(lin),
                         lazy=((true - lin).norm() / lin.norm().clamp_min(1e-30)).item()))
    return rows
