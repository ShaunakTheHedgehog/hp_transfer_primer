"""CompleteP "hero" exercise: a depth ladder of tiny pre-LN transformers on a laptop GPU.

Scaled-down replica of Dey et al. 2025, "Don't be lazy: CompleteP enables compute-efficient
deep transformers" (arXiv 2505.01618):
  * Fig. 3  : learning-rate transfer across depth at fixed tokens-per-parameter (20 TPP)
  * Fig. 2b : init-std transfer across depth (here also at 20 TPP)
  * Fig. 7  : coordinate check, size of the final residual stream after t steps vs depth

This is an exploratory one-file script, not the audited Suite 3 code (which will read its
multipliers from hptp/param_tables.py). The parameterization follows Table 1 of the paper:

  m_N = N / N_base,  m_L = L / L_base
                       SP        muP               alpha in {0.5, 1}
  emb init var         s^2       s^2               s^2
  emb / unemb / fLN LR eta       eta               eta
  hidden init var      s^2       s^2/m_N           s^2/m_N
  hidden W LR          eta       eta/m_N           eta/m_N * m_L^(alpha-1)
  hidden bias, LN LR   eta       eta               eta * m_L^(alpha-1)
  residual branch      x+f(x)    x+f(x)            x + m_L^(-alpha) f(x)
  unemb forward        h W^T     h W^T / m_N       h W^T / m_N
  Adam eps (blocks)    eps       eps/m_N           eps/m_N * m_L^(-alpha)
  Adam eps (emb/unemb) eps       eps/m_N           eps/m_N

Architecture as in the paper, shrunk: decoder-only, pre-LN, untied embeddings, ALiBi, ReLU^2
MLP with 4N hidden, fixed d_head, attention logits scaled by 1/d_head (muP convention).
Byte-level vocab (256). Weight decay 0. Linear warmup (10% of steps) then linear decay to 0.

Usage:
  python ladder.py lr     --workers 3       # LR sweep over the ladder
  python ladder.py init   --workers 3 --lr X
  python ladder.py coord  --lr X
"""
import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(ROOT, "data", "TinyStoriesV2-GPT4-valid.txt")
OUT = os.path.join(ROOT, "results", "completep_hero")

# ---------------------------------------------------------------- base config
N_BASE, L_BASE = 64, 2
D_HEAD = 16
VOCAB = 256
SEQ = 128
BATCH = 32
TPP = 20
SIGMA_BASE = 0.02
EPS_BASE = 1e-12  # paper uses 1e-16; anything this small is effectively zero for fp32 Adam
BETAS = (0.9, 0.95)
VAL_BYTES = 1_500_000

PARAMS = {
    #            residual alpha, width-muP?, depth LR/eps correction?
    "sp":        dict(alpha=0.0, mup=False, depth=False),
    "mup":       dict(alpha=0.0, mup=True,  depth=False),
    "alpha05":   dict(alpha=0.5, mup=True,  depth=True),
    "completep": dict(alpha=1.0, mup=True,  depth=True),
}


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ---------------------------------------------------------------- model
def alibi_mask(n_head, T, dev):
    slopes = torch.tensor([2 ** (-8 * (i + 1) / n_head) for i in range(n_head)], device=dev)
    pos = torch.arange(T, device=dev)
    dist = (pos[:, None] - pos[None, :]).float()           # i - j
    bias = -slopes[:, None, None] * dist                   # (H, T, T)
    bias = bias.masked_fill(dist < 0, float("-inf"))       # causal
    return bias[None]                                      # (1, H, T, T)


class Block(nn.Module):
    def __init__(self, N, resid_mult):
        super().__init__()
        self.N, self.H = N, N // D_HEAD
        self.rm = resid_mult
        self.ln1, self.ln2 = nn.LayerNorm(N), nn.LayerNorm(N)
        self.qkv, self.proj = nn.Linear(N, 3 * N), nn.Linear(N, N)
        self.fc1, self.fc2 = nn.Linear(N, 4 * N), nn.Linear(4 * N, N)

    def forward(self, x, mask):
        B, T, N = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.H, D_HEAD).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0 / D_HEAD)
        x = x + self.rm * self.proj(a.transpose(1, 2).reshape(B, T, N))
        x = x + self.rm * self.fc2(F.relu(self.fc1(self.ln2(x))).square())
        return x


class GPT(nn.Module):
    def __init__(self, N, L, param, sigma):
        super().__init__()
        p = PARAMS[param]
        self.N, self.L, self.p = N, L, p
        self.m_N, self.m_L = N / N_BASE, L / L_BASE
        resid_mult = self.m_L ** (-p["alpha"])
        self.unemb_mult = 1.0 / self.m_N if p["mup"] else 1.0
        self.emb = nn.Embedding(VOCAB, N)
        self.blocks = nn.ModuleList([Block(N, resid_mult) for _ in range(L)])
        self.lnf = nn.LayerNorm(N)
        self.unemb = nn.Linear(N, VOCAB, bias=False)
        hid_std = sigma / math.sqrt(self.m_N) if p["mup"] else sigma
        nn.init.normal_(self.emb.weight, std=sigma)
        nn.init.normal_(self.unemb.weight, std=sigma)
        for b in self.blocks:
            for lin in (b.qkv, b.proj, b.fc1, b.fc2):
                nn.init.normal_(lin.weight, std=hid_std)
                nn.init.zeros_(lin.bias)
        self.register_buffer("mask", alibi_mask(N // D_HEAD, SEQ, self.emb.weight.device), persistent=False)

    def forward(self, idx, return_h=False):
        T = idx.shape[1]
        mask = self.mask[..., :T, :T].to(idx.device)
        h = self.emb(idx)
        for b in self.blocks:
            h = b(h, mask)
        logits = self.unemb(self.lnf(h)) * self.unemb_mult
        return (logits, h) if return_h else logits

    def n_nonemb(self):
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith(("emb", "unemb")))

    def param_groups(self, lr, wd=0.0):
        """Per-group AdamW settings from Table 1."""
        p, m_N, m_L, a = self.p, self.m_N, self.m_L, self.p["alpha"]
        dlr = m_L ** (a - 1) if p["depth"] else 1.0           # depth LR factor (1 at alpha=1)
        wlr = 1.0 / m_N if p["mup"] else 1.0                  # width LR factor for hidden W
        eps_io = EPS_BASE / m_N if p["mup"] else EPS_BASE
        eps_blk = eps_io * (m_L ** (-a) if p["depth"] else 1.0)
        hid_w, hid_other = [], []
        for b in self.blocks:
            for n, q in b.named_parameters():
                (hid_w if n.endswith("weight") and not n.startswith("ln") else hid_other).append(q)
        hid_wd = wd * m_N if p["mup"] else wd
        return [
            dict(params=[self.emb.weight], lr=lr, eps=eps_io, weight_decay=0.0, name="emb"),
            dict(params=[self.unemb.weight], lr=lr, eps=eps_io, weight_decay=0.0, name="unemb"),
            dict(params=list(self.lnf.parameters()), lr=lr, eps=eps_io, weight_decay=0.0, name="lnf"),
            dict(params=hid_w, lr=lr * wlr * dlr, eps=eps_blk, weight_decay=hid_wd, name="hidden_w"),
            dict(params=hid_other, lr=lr * dlr, eps=eps_blk, weight_decay=0.0, name="hidden_b_ln"),
        ]


# ---------------------------------------------------------------- data
_DATA_CACHE = {}


def load_data(dev):
    if "d" not in _DATA_CACHE:
        raw = torch.frombuffer(bytearray(open(DATA, "rb").read()), dtype=torch.uint8)
        train, val = raw[:-VAL_BYTES], raw[-VAL_BYTES:]
        n = len(train) // (SEQ + 1)
        chunks = train[: n * (SEQ + 1)].view(n, SEQ + 1).to(dev)
        nv = min(256, len(val) // (SEQ + 1))
        vchunks = val[: nv * (SEQ + 1)].view(nv, SEQ + 1).to(dev)
        _DATA_CACHE["d"] = (chunks, vchunks)
    return _DATA_CACHE["d"]


@torch.no_grad()
def val_loss(model, vchunks):
    model.eval()
    tot = 0.0
    for i in range(0, len(vchunks), 64):
        c = vchunks[i : i + 64].long()
        logits = model(c[:, :-1])
        tot += F.cross_entropy(logits.reshape(-1, VOCAB), c[:, 1:].reshape(-1), reduction="sum").item()
    model.train()
    return tot / (len(vchunks) * SEQ)


# ---------------------------------------------------------------- one training run
def train_run(param, L, lr, sigma, seed, N=N_BASE, tpp=TPP, tokens=None):
    """tokens=None -> train for tpp * (non-embedding params) tokens; else a fixed token budget."""
    dev = device()
    chunks, vchunks = load_data(dev)
    torch.manual_seed(seed)
    model = GPT(N, L, param, sigma).to(dev)
    n_params = model.n_nonemb()
    if tokens is None:
        tokens = tpp * n_params
    else:
        tpp = tokens / n_params
    steps = max(1, round(tokens / (BATCH * SEQ)))
    assert steps * BATCH <= len(chunks), f"not enough data: {steps * BATCH} > {len(chunks)} sequences"
    warm = max(1, int(0.1 * steps))
    opt = torch.optim.AdamW(model.param_groups(lr), betas=BETAS)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else max(0.0, (steps - t) / (steps - warm)))
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(chunks), generator=g)[: steps * BATCH].to(dev)
    curve, diverged, t0 = [], False, time.time()
    for t in range(steps):
        c = chunks[perm[t * BATCH : (t + 1) * BATCH]].long()
        loss = F.cross_entropy(model(c[:, :-1]).reshape(-1, VOCAB), c[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if t % 50 == 0 or t == steps - 1:
            lv = loss.item()
            curve.append((t, lv))
            if not math.isfinite(lv) or lv > 10:
                diverged = True
                break
    vl = float("nan") if diverged else val_loss(model, vchunks)
    if not math.isfinite(vl):
        diverged = True
    return dict(param=param, N=N, L=L, lr=lr, sigma=sigma, seed=seed, tpp=tpp, n_nonemb=n_params,
                tokens=steps * BATCH * SEQ, steps=steps, val_loss=vl, diverged=diverged,
                train_curve=curve, secs=time.time() - t0)


# ---------------------------------------------------------------- coordinate check (Fig. 7)
def coord_run(param, L, lr, sigma, seed, n_steps=10, batch=4, N=N_BASE):
    """Track the final residual stream h_L (input to final LN) on a fixed batch for n_steps of
    constant-LR AdamW. Records RMS(h_L), RMS(h_L - h_L^0), RMS(logits - logits^0)."""
    dev = device()
    chunks, vchunks = load_data(dev)
    torch.manual_seed(seed)
    model = GPT(N, L, param, sigma).to(dev)
    opt = torch.optim.AdamW(model.param_groups(lr), betas=BETAS)
    xfix = vchunks[:8, :-1].long()
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(chunks), generator=g)[: n_steps * batch].to(dev)
    rms = lambda z: z.pow(2).mean().sqrt().item()
    # branch outputs *before* the m_L^-alpha multiplier: tests "complete" (non-lazy) feature
    # learning inside each block (cf. CompleteP Sec. 6 / Fig. 6)
    branch = {}
    for li, b in enumerate(model.blocks):
        b.proj.register_forward_hook(lambda m, i, o, li=li: branch.__setitem__(("attn", li), o.detach()))
        b.fc2.register_forward_hook(lambda m, i, o, li=li: branch.__setitem__(("mlp", li), o.detach()))
    rows = []
    with torch.no_grad():
        lg0, h0 = model(xfix, return_h=True)
        br0 = dict(branch)
    for t in range(n_steps + 1):
        with torch.no_grad():
            lg, h = model(xfix, return_h=True)
        d_attn = sum(rms(branch[("attn", i)] - br0[("attn", i)]) for i in range(L)) / L
        d_mlp = sum(rms(branch[("mlp", i)] - br0[("mlp", i)]) for i in range(L)) / L
        rows.append(dict(param=param, L=L, lr=lr, sigma=sigma, seed=seed, step=t, h_rms=rms(h),
                         dh_rms=rms(h - h0), dlogit_rms=rms(lg - lg0),
                         dbranch_attn=d_attn, dbranch_mlp=d_mlp))
        if t == n_steps:
            break
        c = chunks[perm[t * batch : (t + 1) * batch]].long()
        loss = F.cross_entropy(model(c[:, :-1]).reshape(-1, VOCAB), c[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return rows


# ---------------------------------------------------------------- task queue across worker procs
def task_key(t):
    return "_".join(f"{k}{t[k]}" for k in sorted(t))


def append_jsonl(path, rows):
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        for r in rows:
            f.write(json.dumps(r) + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)


def claim(claim_dir, key):
    try:
        os.close(os.open(os.path.join(claim_dir, key), os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def worker(tasks, tag, wid):
    claim_dir = os.path.join(OUT, f"claims_{tag}")
    out = os.path.join(OUT, f"{tag}.jsonl")
    for t in tasks:
        if not claim(claim_dir, task_key(t)):
            continue
        t0 = time.time()
        if t["kind"] == "coord":
            rows = coord_run(t["param"], t["L"], t["lr"], t["sigma"], t["seed"])
        else:
            rows = [train_run(t["param"], t["L"], t["lr"], t["sigma"], t["seed"], tokens=t.get("tokens"))]
        append_jsonl(out, rows)
        r = rows[-1]
        print(f"[w{wid}] {t['param']:>9} L={t['L']:<3} lr=2^{math.log2(t['lr']):+.1f} "
              f"sigma={t['sigma']:.4f} -> {r.get('val_loss', r.get('h_rms')):.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)


def build_tasks(args):
    params = args.params.split(",")
    depths = [int(x) for x in args.depths.split(",")]
    if args.mode == "lr":
        grid = [2.0 ** e for e in frange(args.lr_lo, args.lr_hi, args.lr_step)]
        tasks = [dict(kind="train", param=p, L=L, lr=lr, sigma=args.sigma, seed=s)
                 for s in range(args.seeds) for lr in grid for L in depths for p in params]
    elif args.mode == "init":
        grid = [2.0 ** e for e in frange(args.sig_lo, args.sig_hi, args.sig_step)]
        tasks = [dict(kind="train", param=p, L=L, lr=args.lr, sigma=sg, seed=s)
                 for s in range(args.seeds) for sg in grid for L in depths for p in params]
    else:
        tasks = [dict(kind="coord", param=p, L=L, lr=args.lr, sigma=args.sigma, seed=s)
                 for s in range(args.seeds) for L in depths for p in params]
    if args.tokens:
        for t in tasks:
            if t["kind"] == "train":
                t["tokens"] = args.tokens
    # biggest runs first so the workers finish together
    tasks.sort(key=lambda t: -t["L"])
    return tasks


def frange(lo, hi, step):
    n = int(round((hi - lo) / step))
    return [lo + i * step for i in range(n + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["lr", "init", "coord", "bench"])
    ap.add_argument("--params", default="mup,completep")
    ap.add_argument("--depths", default="2,4,8,16")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2 ** -6)
    ap.add_argument("--sigma", type=float, default=SIGMA_BASE)
    ap.add_argument("--lr-lo", type=float, default=-11)
    ap.add_argument("--lr-hi", type=float, default=-3)
    ap.add_argument("--lr-step", type=float, default=1)
    ap.add_argument("--sig-lo", type=float, default=-8)
    ap.add_argument("--sig-hi", type=float, default=-1)
    ap.add_argument("--sig-step", type=float, default=1)
    ap.add_argument("--tokens", type=int, default=None, help="fixed token budget instead of 20 TPP")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--worker-id", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if args.mode == "bench":
        for L in [int(x) for x in args.depths.split(",")]:
            dev = device()
            chunks, _ = load_data(dev)
            m = GPT(N_BASE, L, "completep", SIGMA_BASE).to(dev)
            opt = torch.optim.AdamW(m.param_groups(1e-3), betas=BETAS)
            c = chunks[:BATCH].long()
            for i in range(25):
                if i == 5:
                    torch.mps.synchronize(); t0 = time.time()
                loss = F.cross_entropy(m(c[:, :-1]).reshape(-1, VOCAB), c[:, 1:].reshape(-1))
                opt.zero_grad(); loss.backward(); opt.step()
            loss.item(); dt = (time.time() - t0) / 20
            steps = TPP * m.n_nonemb() / (BATCH * SEQ)
            print(f"L={L:3d} nonemb={m.n_nonemb():,} step={dt*1e3:.1f}ms tok/s={BATCH*SEQ/dt:,.0f} "
                  f"20TPP steps={steps:.0f} est={steps*dt:.0f}s")
        return

    tag = args.tag or args.mode
    os.makedirs(os.path.join(OUT, f"claims_{tag}"), exist_ok=True)
    tasks = build_tasks(args)
    if args.worker_id is not None:
        worker(tasks, tag, args.worker_id)
        return
    print(f"{len(tasks)} tasks, {args.workers} workers, tag={tag}", flush=True)
    with open(os.path.join(OUT, f"{tag}_args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)
    procs = [subprocess.Popen([sys.executable, __file__] + sys.argv[1:] + ["--worker-id", str(w), "--tag", tag])
             for w in range(args.workers)]
    for p in procs:
        p.wait()
    print("done", flush=True)


if __name__ == "__main__":
    main()
