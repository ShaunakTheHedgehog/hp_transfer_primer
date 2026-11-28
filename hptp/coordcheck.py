"""Coordinate-check gate (cf. Dey et al. 2025 Fig. 7), run with each ladder's own settings.

Train a model for `steps` AdamW steps at a constant LR (no warmup: ten steps into a real warmup the LR would
still be ~0) with the ladder's batch size, init std, weight decay and clipping, and after each step
t = 0..steps measure on a fixed batch of `measure_seqs` validation sequences (never trained on):
    fro_h_vs_1   ||h_L^t - h_L^1||_F      (the paper's Fig. 7 quantity; h_L = output of the last residual add)
    fro_h_vs_0   ||h_L^t - h_L^0||_F
    fro_h        ||h_L^t||_F
    rms_h, rms_dh            RMS(h_L^t), RMS(h_L^t - h_L^0)   (per-coordinate units: needed when N varies)
    rms_dlogits              RMS(logits^t - logits^0)
    rms_dattn, rms_dmlp      per-block RMS change of the attention / MLP branch output before the m_L^-alpha
                             multiplier, averaged over blocks
    attn_logit_rms_mean, attn_logit_max   q.k/d_head (before ALiBi)

After the first update it also writes one row per block to <results>/<phase>/blocks/<run_id>.parquet:
    d2_rms   RMS change of block l's output from block l's own update with its input held fixed
             (Desideratum 2, exact form; L * d2_rms should not depend on L for alpha in {0.5, 1})
    lazy     Eq. 4 laziness ratio for that update (true change vs linearization)

    python -m hptp.coordcheck --config slurm/configs/s3/A0_gpu40.jsonl --index 3
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
from dataclasses import asdict, dataclass, fields

import pandas as pd
import torch

from hptp.coordlog import Probe, block_probe
from hptp.data import TokenData
from hptp.models.prelN_gpt import ModelConfig, PreLNGPT
from hptp.optim.groups import make_adamw
from hptp.train import pick_device


@dataclass
class CoordConfig:
    run_id: str
    phase: str
    scheme: str
    N: int
    L: int
    eta: float = 2.0 ** -8
    ladder: str = "A"
    d_head: int = 64
    n_base: int = 256
    l_base: int = 2
    vocab_size: int = 50304
    seq_len: int = 2048
    sigma: float = 0.02
    seed: int = 0
    batch: int = 4              # training batch (sequences per step): the ladder's B
    micro: int = 4              # micro-batch for gradient accumulation
    measure_seqs: int = 4       # fixed measurement batch (validation sequences)
    steps: int = 10
    lam: float = 0.0            # decoupled weight decay lambda_base (the ladder's value; hidden gets lam * m_N)
    eps_base: float = 1e-16
    grad_clip: float | None = None
    block_probe: bool = True    # per-block Desideratum-2 / laziness rows after the first update
    attn_impl: str = "auto"
    dtype: str = "bf16"
    grad_ckpt: bool = False
    gpu_class: str = ""
    kind: str = "coord"
    notes: str = ""
    data_dir: str = ""
    results_dir: str = ""

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown coord config keys: {sorted(unknown)}")
        return cls(**d)


def coord_run(cfg: CoordConfig, device=None, param_dtype=torch.float32):
    """Returns (per-step DataFrame, per-block DataFrame or None)."""
    device = device or pick_device()
    cuda = device.type == "cuda"
    attn = cfg.attn_impl if cfg.attn_impl != "auto" else ("flex" if cuda else "sdpa")
    mc = ModelConfig(n_embd=cfg.N, n_layer=cfg.L, scheme=cfg.scheme, d_head=cfg.d_head, n_base=cfg.n_base,
                     l_base=cfg.l_base, vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, sigma=cfg.sigma,
                     attn_impl=attn)
    model = PreLNGPT(mc, seed=cfg.seed).to(device=device, dtype=param_dtype)
    model.grad_ckpt = cfg.grad_ckpt
    opt = make_adamw(model, eta=cfg.eta, eps=cfg.eps_base, lam=cfg.lam)
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if (cuda and cfg.dtype == "bf16") \
        else contextlib.nullcontext

    data_dir = cfg.data_dir or os.environ.get("HPTP_DATA", "")
    data = TokenData(data_dir, cfg.seq_len)
    order = data.order(cfg.seed, cfg.steps * cfg.batch)        # the same first batches as the real runs
    xm = torch.from_numpy(next(data.val_batches(cfg.measure_seqs * cfg.seq_len, cfg.measure_seqs))).to(device)
    xfix = xm[:, :-1]
    probe = Probe(mc, cfg.seed, xfix, device=device, param_dtype=param_dtype, autocast=autocast)

    micro = min(cfg.micro, cfg.batch)
    while cfg.batch % micro:
        micro -= 1
    accum = cfg.batch // micro
    fro = lambda z: z.pow(2).sum().sqrt().item()
    rms = lambda z: z.pow(2).mean().sqrt().item()

    @torch.no_grad()
    def hidden():
        with autocast():
            _, h = model(xfix, return_hidden=True)
        return h.float()

    h0 = hidden()
    h1 = None
    rows, block_rows = [], None
    for t in range(cfg.steps + 1):
        h = h0 if t == 0 else hidden()
        if t == 1:
            h1 = h
        s, _ = probe.measure(model, opt if t > 0 else None)
        rows.append(dict(step=t, fro_h=fro(h), fro_h_vs_0=fro(h - h0),
                         fro_h_vs_1=float("nan") if h1 is None else fro(h - h1),
                         rms_h=rms(h), rms_dh=rms(h - h0), rms_dlogits=s["rms_dlogits"],
                         rms_dattn=s["rms_dattn_mean"], rms_dmlp=s["rms_dmlp_mean"],
                         attn_logit_rms_mean=s["attn_logit_rms_mean"], attn_logit_max=s["attn_logit_max"]))
        if t == cfg.steps:
            break
        seqs = torch.from_numpy(data.get_seqs(order[t * cfg.batch:(t + 1) * cfg.batch])).to(device)
        loss_acc = 0.0
        for i in range(0, cfg.batch, micro):
            x, y = seqs[i:i + micro, :-1], seqs[i:i + micro, 1:]
            with autocast():
                _, loss = model(x, y)
            (loss / accum).backward()
            loss_acc += loss.item() / accum
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip or float("inf"))
        old = copy.deepcopy(model) if (t == 0 and cfg.block_probe) else None
        opt.step()
        opt.zero_grad(set_to_none=True)
        rows[-1]["train_loss"] = loss_acc
        rows[-1]["grad_norm"] = gn.item()
        if old is not None:
            old.grad_ckpt = model.grad_ckpt = False
            block_rows = pd.DataFrame(block_probe(old, model, xfix[:, :min(256, xfix.shape[1])]))
            model.grad_ckpt = cfg.grad_ckpt
            del old
    meta = {k: (v if v is not None else float("nan")) for k, v in asdict(cfg).items()
            if k not in ("data_dir", "results_dir")}
    df = pd.DataFrame(rows).assign(**meta)
    if block_rows is not None:
        block_rows = block_rows.assign(**meta)
    return df, block_rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--index", type=int)
    ap.add_argument("--json")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.json:
        d = json.loads(a.json)
    else:
        with open(a.config) as f:
            d = json.loads([l for l in f if l.strip()][a.index])
    cfg = CoordConfig.from_dict(d)
    res = cfg.results_dir or os.environ.get("HPTP_RESULTS", "results/raw")
    out = os.path.join(res, cfg.phase, cfg.run_id + ".parquet")
    if os.path.exists(out) and not a.force:
        print(f"[skip] {out}")
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df, blocks = coord_run(cfg)
    if blocks is not None:
        bdir = os.path.join(res, cfg.phase, "blocks")
        os.makedirs(bdir, exist_ok=True)
        blocks.to_parquet(os.path.join(bdir, cfg.run_id + ".parquet"))
    df.to_parquet(out)                     # written last: marks the run done
    print(df[["step", "fro_h_vs_1", "rms_dh", "rms_dmlp"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
