"""AdamW parameter groups built from hptp.param_tables (Table 1 of Dey et al. 2025).

Every group stores `lr_mult` = its LR relative to the swept base LR eta, so the LR schedule can set
group["lr"] = eta * schedule(t) * group["lr_mult"]. PyTorch's AdamW applies decoupled weight decay as
p -= lr_group * wd_group * p, so tau_EMA = 1 / (eta_base * lambda_base * n_steps) (App. G.1) is
width-invariant for hidden weights: (eta / m_N) * (lambda * m_N) = eta * lambda.
"""
from __future__ import annotations

import torch

from hptp import param_tables as pt


def build_param_groups(model, *, eta: float, eps: float, lam: float) -> list[dict]:
    cfg = model.cfg
    gs = pt.group_settings(cfg.scheme, cfg.m_N, cfg.m_L, sigma=cfg.sigma, eta=eta, eps=eps, lam=lam)
    groups = []
    for g, items in model.named_groups().items():
        if not items:
            continue
        groups.append(dict(
            params=[p for _, p in items],
            param_names=[n for n, _ in items],
            name=g,
            lr=gs[g]["lr"],
            lr_mult=gs[g]["lr"] / eta,
            eps=gs[g]["eps"],
            weight_decay=gs[g]["wd"],
        ))
    return groups


def make_adamw(model, *, eta: float, eps: float, lam: float, betas=(0.9, 0.95), fused: bool | None = None):
    groups = build_param_groups(model, eta=eta, eps=eps, lam=lam)
    # torch's AdamW ignores unknown keys in param groups (name, lr_mult, param_names are kept for logging).
    kw = {}
    if fused is None:
        fused = next(model.parameters()).is_cuda
    if fused:
        kw["fused"] = True
    return torch.optim.AdamW(groups, betas=betas, **kw)


def describe(opt) -> list[dict]:
    """Per-group summary (for logging and tests)."""
    return [dict(name=g["name"], n=sum(p.numel() for p in g["params"]), lr=g["lr"], lr_mult=g["lr_mult"],
                 eps=g["eps"], weight_decay=g["weight_decay"]) for g in opt.param_groups]
