"""Pre-flight check of real Ladder A run configs before submitting (notes/suite03_recipe.md Sec. 7a).

    python scripts/preflight_ladderA.py slurm/configs/s3 AT0 A0
    python scripts/preflight_ladderA.py slurm/configs/s3 A1 AT1 --tau 0.177828 --eta-center 0.0078125 --init
    python scripts/preflight_ladderA.py slurm/configs/s3 A3 --tau 0.177828 --eta-center 0.0078125 --a1 <A1.parquet>

Every expected value below is written out here, independently of make_configs.py and of RunConfig's defaults, and
EVERY field of every config is compared (a field this script does not know about fails). Per config:
  * train runs: all fixed settings (FIXED_TRAIN), N = 256, ladder A, scheme, explicit tau_ema; tokens, Eq. 46 batch,
    steps and warmup against the recipe table (and against the code's own runtime sizing); micro-batch divides B;
    GPU class, micro-batch, grad checkpointing and time limit against the hardware table; lambda as train.py will
    compute it, against 1 / (tau * eta * steps) from the table;
  * coordinate gates (A0): all fixed settings (FIXED_COORD), the ladder's B, lambda from tau = 0.1 with the full
    run's steps, gradient checkpointing for L >= 64.
Per phase: the exact set of runs (grid, schemes, depths, seeds, count), one tau where there must be one (equal to
--tau when given; AT1's eta equal to --eta-center when given), unique run ids. With --init: at every depth present, init std per group = sigma and identical
initial weights across schemes. A3: every eta is an integer power of 2 and each scheme carries eta*_base (--eta-center);
with --a1 the whole per-scheme eta set is recomputed from the collected A1 results by expected_a3 below (its own
code, exact rational arithmetic for the straight-line fit). Exits non-zero at the first failed check (audit 2026-11-29, finding 1).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from dataclasses import asdict, fields

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from hptp.coordcheck import CoordConfig  # noqa: E402
from hptp.flops import run_size, warmup_steps  # noqa: E402
from hptp.param_tables import lambda_from_tau  # noqa: E402
from hptp.train import RunConfig  # noqa: E402

# recipe Sec. 7a: L -> (P_total M, tokens B, batch, steps, warmup, GPU class, micro, grad ckpt, time limit h)
TABLE = {2: (27.3, 0.546, 32, 8335, 834, "mig", 4, False, 4.14),
         4: (28.9, 0.578, 32, 8817, 882, "mig", 4, False, 5.26),
         8: (32.1, 0.641, 32, 9781, 978, "mig", 4, False, 7.44),
         16: (38.4, 0.767, 48, 7807, 781, "mig", 4, False, 12.62),
         32: (51.0, 1.020, 88, 5661, 566, "full", 11, False, 4.79),
         64: (76.3, 1.526, 152, 4901, 490, "full", 8, False, 12.56),
         128: (126.8, 2.537, 232, 5339, 534, "full", 8, False, 24.0)}
SCHEMES = {"mup", "alpha05", "completep"}
TAU_GRID = [float(f"{0.01 * 10 ** (k / 4):.6g}") for k in range(8)]          # 0.01 .. 0.562
ETA_GRID = [2.0 ** e for e in range(-11, -3)]                                 # 2^-11 .. 2^-4
VOCAB_TRUE = 50257

FIXED_TRAIN = dict(N=256, ladder="A", d_head=64, n_base=256, l_base=2, vocab_size=50304, seq_len=2048, sigma=0.02,
                   seed=0, data_seed=None, tpp=20.0, tokens=None, batch_size=None, eps_base=1e-16, beta1=0.9,
                   beta2=0.95, grad_clip=1.0, stop_after_frac=1.0, max_steps=None, eval_points=10,
                   eval_tokens_periodic=1_000_000, eval_tokens_final=20_000_000, log_every=20, compile=True,
                   attn_impl="auto", dtype="bf16", ckpt_every_min=30.0, kind="train", snapshots="",
                   snapshot_dtype="bf16", snapshot_opt=False, coord_log=True, coord_probe_seqs=4,
                   coord_probe_len=256, coord_every_frac=0.05, noise_log=True, wandb=False, data_dir="",
                   runs_dir="", results_dir="")
VARY_TRAIN = {"run_id", "phase", "scheme", "L", "eta", "tau_ema", "micro_batch", "gpu_class", "grad_ckpt", "notes"}
FIXED_COORD = dict(N=256, ladder="A", d_head=64, n_base=256, l_base=2, vocab_size=50304, seq_len=2048, sigma=0.02,
                   eta=2.0 ** -8, micro=4, measure_seqs=4, steps=10, eps_base=1e-16, grad_clip=1.0, block_probe=True,
                   attn_impl="auto", dtype="bf16", gpu_class="gpu40", kind="coord", data_dir="", results_dir="")
VARY_COORD = {"run_id", "phase", "scheme", "L", "seed", "batch", "lam", "grad_ckpt", "notes"}


def check(cond, msg):
    if not cond:
        print(f"FAIL: {msg}")
        sys.exit(1)


def close(a, b, rel=1e-9):
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= rel * max(abs(b), 1e-300))


def load(cfg_dir, phase):
    rows = []
    for f in sorted(glob.glob(os.path.join(cfg_dir, f"{phase}_*.jsonl"))):
        if os.path.basename(f)[len(phase) + 1:-6] not in ("mig", "gpu40", "full", "full_short"):
            continue                                         # e.g. phase A1 must not pick up A1x files
        rows += [json.loads(l) for l in open(f) if l.strip()]
    return rows


def _fixed(d, cfg, fixed, vary, rid):
    names = {f.name for f in fields(type(cfg))}
    check(set(fixed) | vary == names, f"{rid}: config fields changed; update this script ({sorted(names ^ (set(fixed) | vary))})")
    full = asdict(cfg)
    for k, v in fixed.items():
        ok = close(full[k], v) if isinstance(v, float) else full[k] == v
        check(ok, f"{rid}: {k} = {full[k]!r}, expected {v!r}")


def check_train(d, phase):
    check("tau_ema" in d, f"{d.get('run_id')}: tau_ema not written explicitly")
    r = RunConfig.from_dict(d)
    _fixed(d, r, FIXED_TRAIN, VARY_TRAIN, r.run_id)
    check(r.phase == phase and r.scheme in SCHEMES and r.L in TABLE, f"{r.run_id}: phase / scheme / L")
    check(r.L != 2 or (r.scheme == "mup" and "shared_base" in r.notes), f"{r.run_id}: L = 2 must be the shared base")
    check(r.tau_ema is None or r.tau_ema > 0, f"{r.run_id}: tau_ema {r.tau_ema}")
    P, tok, B, steps, warm, cls, micro, ckpt, tl = TABLE[r.L]
    s = run_size(r.N, r.L, tpp=r.tpp, T=r.seq_len, vocab=r.vocab_size, tokens=r.tokens, batch_size=r.batch_size)
    check(abs(s["P_total"] / 1e6 - P) < 0.1 and abs(s["tokens"] / 1e9 - tok) < 0.001, f"{r.run_id}: size {s}")
    check((s["batch_size"], s["steps"]) == (B, steps), f"{r.run_id}: B, steps = {s['batch_size']}, {s['steps']}")
    check(warmup_steps(steps, B * r.seq_len) == warm, f"{r.run_id}: warmup")
    check(B % r.micro_batch == 0 and B // r.micro_batch >= 2, f"{r.run_id}: micro {r.micro_batch} vs B {B}")
    check((r.gpu_class, r.micro_batch, r.grad_ckpt) == (cls, micro, ckpt),
          f"{r.run_id}: hardware {(r.gpu_class, r.micro_batch, r.grad_ckpt)} != {(cls, micro, ckpt)}")
    tlim = float(r.notes.split("tlim_h=")[1].split(";")[0])
    check(abs(tlim - tl) < 0.02, f"{r.run_id}: time limit {tlim} != {tl}")
    lam_code = lambda_from_tau(r.tau_ema, r.eta, s["steps"])                # what train.py will use
    lam_ref = 0.0 if r.tau_ema is None else 1.0 / (r.tau_ema * r.eta * steps)
    check(close(lam_code, lam_ref, 1e-12), f"{r.run_id}: lambda {lam_code} != {lam_ref}")
    return r, lam_ref


def check_coord(d, phase):
    c = CoordConfig.from_dict(d)
    _fixed(d, c, FIXED_COORD, VARY_COORD, c.run_id)
    check(c.phase == phase and c.scheme in SCHEMES and c.seed in (0, 1, 2), f"{c.run_id}: phase / scheme / seed")
    steps_full = run_size(256, c.L)["steps"]
    B = TABLE[c.L][2] if c.L in TABLE else run_size(256, c.L)["batch_size"]
    check(c.batch == B and c.batch % c.micro == 0, f"{c.run_id}: batch {c.batch} != {B}")
    check(close(c.lam, 1.0 / (0.1 * 2.0 ** -8 * steps_full), 1e-12), f"{c.run_id}: lambda {c.lam}")
    check(c.grad_ckpt == (c.L >= 64), f"{c.run_id}: grad_ckpt")
    return c


def _on_grid(x, grid):
    return any(close(x, g, 1e-9) for g in grid)


def expected_a3(a1_path) -> dict:
    """The A3 log2-eta set per scheme, recomputed from the collected A1 results (rule agreed 2026-12-01, recipe Sec.
    7a.6), independently of select_followups.py:
      eta*(L) = grid argmin of the mean final val loss (diverged = +inf); eta*_base from the shared L = 2 row;
      p  = least-squares line of log2 eta*(L) on log2 L over L = 8..64, at L = 128 (exact, with Fractions);
           p a half-integer h + 1/2 -> {h-1, h, h+1, h+2}; else r = nearest integer -> {r-1, r, r+1};
      pv = the same line through the parabola vertices (best point and its two neighbours) -> n = nearest integer,
           add {n-1, n, n+1};  then add eta*_base."""
    from fractions import Fraction
    import numpy as np
    import pandas as pd
    df = pd.read_parquet(a1_path)
    if "kind" in df:
        df = df[df.kind.fillna("train") == "train"]
    df = df.assign(e=np.round(np.log2(df.eta)).astype(int), v=np.where(df.diverged, np.inf, df.val_loss))

    def curve(sub):
        g = sub.groupby("e").v.mean().sort_index()
        return list(g.index), list(g.values)

    def argmin_and_vertex(sub):
        x, y = curve(sub)
        i = min(range(len(y)), key=lambda k: y[k])
        if 0 < i < len(x) - 1 and x[i + 1] - x[i] == 1 and x[i] - x[i - 1] == 1 and all(map(math.isfinite, y[i - 1:i + 2])):
            c = y[i - 1] - 2 * y[i] + y[i + 1]
            return x[i], (x[i] + 0.5 * (y[i - 1] - y[i + 1]) / c) if c > 0 else float(x[i])
        return x[i], float(x[i])

    base = argmin_and_vertex(df[df.L == 2])[0]
    out = {}
    for s in sorted(set(df[df.L >= 8].scheme)):
        pts = [(int(math.log2(L)),) + argmin_and_vertex(df[(df.scheme == s) & (df.L == L)]) for L in (8, 16, 32, 64)]
        xs = [Fraction(p[0]) for p in pts]
        xm = sum(xs) / 4
        sxx = sum((x - xm) ** 2 for x in xs)

        def at7(ys):
            ym = sum(ys) / 4
            return ym + sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / sxx * (7 - xm)

        p = at7([Fraction(q[1]) for q in pts])
        pv = float(at7([Fraction(q[2]) for q in pts]))
        h = math.floor(p)
        etas = {h - 1, h, h + 1, h + 2} if p - h == Fraction(1, 2) else {round(p) - 1, round(p), round(p) + 1}
        n = math.floor(pv + 0.5)
        out[s] = sorted(etas | {n - 1, n, n + 1, base})
    return out


def check_phase(ph, rows, tau_expect, eta_expect=None, a3_expect=None):
    ids = [d["run_id"] for d in rows]
    check(len(ids) == len(set(ids)), f"{ph}: duplicate run ids")
    if ph == "A0":
        cs = [check_coord(d, ph) for d in rows]
        got = sorted((c.L, c.scheme, c.seed) for c in cs)
        want = sorted((L, s, k) for L in (2, 4, 8, 16, 32, 64, 128, 256) for s in SCHEMES for k in (0, 1, 2))
        check(got == want, f"A0: run set differs ({len(got)} vs {len(want)})")
        return f"{len(cs)} coordinate gates"
    rs = [check_train(d, ph) for d in rows]
    runs = [r for r, _ in rs]
    taus = {r.tau_ema for r in runs}
    cells = sorted((r.L, r.scheme, round(math.log2(r.eta), 6), r.tau_ema or 0.0) for r in runs)
    deep = lambda Ls: [(L, s) for L in Ls for s in (("mup",) if L == 2 else sorted(SCHEMES))]
    if ph == "AT0":
        want = sorted((2, "mup", float(e), t) for t in TAU_GRID + [0.0] for e in range(-11, -3))
        check(cells == want, f"AT0: run set differs ({len(cells)} runs)")
    else:
        check(len(taus) == 1 or ph == "AT1" or ph == "AT0x", f"{ph}: several tau values {taus}")
        if ph in ("A1", "A1x", "A3", "A3x", "A2"):
            t = taus.pop()
            taus.add(t)
            check(t is not None and t > 0, f"{ph}: tau must be positive, got {t}")
            if tau_expect is not None:
                check(close(t, tau_expect, 1e-6), f"{ph}: tau {t} != expected {tau_expect}")
        if ph == "A1":
            want = sorted((L, s, float(e), t) for (L, s) in deep((2, 4, 8, 16, 32, 64)) for e in range(-11, -3)
                          for t in taus)
            check(cells == want, f"A1: run set differs ({len(cells)} runs)")
        if ph == "AT1":
            check(len({r.eta for r in runs}) == 1 and _on_grid(runs[0].eta, ETA_GRID), f"AT1: eta")
            if eta_expect is not None:
                check(close(runs[0].eta, eta_expect, 1e-9), f"AT1: eta {runs[0].eta} != expected {eta_expect}")
            ts = sorted(taus)
            check(len(ts) == 5 and all(abs(math.log10(ts[i + 1] / ts[i]) - 0.25) < 1e-4 for i in range(4)),
                  f"AT1: tau values {ts}")
            if tau_expect is not None:
                check(close(ts[2], tau_expect, 1e-6), f"AT1: centre {ts[2]} != {tau_expect}")
            want = sorted((L, s, round(math.log2(runs[0].eta), 6), t) for L in (16, 32) for s in SCHEMES for t in ts)
            check(cells == want, f"AT1: run set differs ({len(cells)} runs)")
        if ph in ("A3", "A3x"):
            check({r.L for r in runs} == {128}, f"{ph}: depth")
            per = {s: sum(r.scheme == s for r in runs) for s in SCHEMES}
            check(ph == "A3x" or all(3 <= n <= 4 for n in per.values()), f"A3: runs per scheme {per}")
            check(all(close(math.log2(r.eta), round(math.log2(r.eta)), 1e-12) for r in runs),
                  f"{ph}: eta off the octave lattice {sorted({math.log2(r.eta) for r in runs})}")
            got = {s: sorted(round(math.log2(r.eta)) for r in runs if r.scheme == s) for s in SCHEMES}
            if ph == "A3" and eta_expect is not None:
                e0 = round(math.log2(eta_expect))
                check(all(e0 in v for v in got.values()), f"A3: eta*_base 2^{e0} missing for a scheme: {got}")
            if ph == "A3" and a3_expect is not None:
                check(got == a3_expect, f"A3: eta set {got} != recomputed from A1 {a3_expect}")
        if ph == "AT0x":
            check({r.L for r in runs} == {2}, "AT0x: depth")
    lams = [l for _, l in rs if l > 0]
    return (f"{len(runs)} runs; tau {sorted(taus, key=lambda t: t or 0)}; log2 eta "
            f"{sorted({round(math.log2(r.eta), 3) for r in runs})}; lambda {min(lams):.3g} .. {max(lams):.3g}"
            + (f" (+{len(rs) - len(lams)} with no decay)" if len(lams) < len(rs) else ""))


def check_init(rows):
    """At every depth present: init std per group / sigma = 1 and identical starting weights across schemes."""
    import torch
    from hptp.models.prelN_gpt import PreLNGPT
    tr = [RunConfig.from_dict(d) for d in rows if d.get("kind") == "train"]
    x = torch.randint(0, VOCAB_TRUE, (2, 129), generator=torch.Generator().manual_seed(0))
    for L in sorted({r.L for r in tr}):
        by = {}
        for r in tr:
            if r.L == L:
                by.setdefault(r.scheme, r)
        ws = {}
        for s, r in sorted(by.items()):
            m = PreLNGPT(r.model_config("sdpa"), seed=r.seed)
            g = m.named_groups()
            std = {k: torch.cat([p.detach().flatten() for _, p in v]).std().item() / r.sigma for k, v in g.items()
                   if k in ("emb", "hidden_w", "unemb")}
            with torch.no_grad():
                _, loss = m(x[:, :-1], x[:, 1:])
            ws[s] = torch.cat([p.detach().flatten() for p in m.parameters()])
            print(f"   init L={L:3d} {s:9s} " + " ".join(f"{k} {v:.3f}σ" for k, v in std.items()) +
                  f" | init loss {loss.item():.3f} (ln V = {math.log(VOCAB_TRUE):.3f})")
            check(all(abs(v - 1) < 0.02 for v in std.values()), f"L={L} {s}: init std off: {std}")
        same = all(torch.equal(ws[s], next(iter(ws.values()))) for s in ws)
        check(same, f"L={L}: schemes do not share initial weights")
        if len(ws) > 1:
            print(f"   L={L}: identical initial weights across {sorted(ws)}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg_dir")
    ap.add_argument("phases", nargs="+")
    ap.add_argument("--tau", type=float, default=None, help="tau* the A1/A3/AT1 configs must carry (from AT0)")
    ap.add_argument("--eta-center", type=float, default=None, help="eta*_base the AT1 configs must carry (from AT0)")
    ap.add_argument("--init", action="store_true", help="also build models (a few seconds per depth)")
    ap.add_argument("--a1", default=None, help="collected A1 parquet: recompute and check A3's eta set")
    a = ap.parse_args(argv)
    a3_expect = expected_a3(a.a1) if a.a1 else None
    if a3_expect:
        print(f"A3 eta sets recomputed from {a.a1}: {a3_expect}")
    for ph in a.phases:
        rows = load(a.cfg_dir, ph)
        check(rows, f"{ph}: no configs in {a.cfg_dir}")
        print(f"{ph}: OK, {check_phase(ph, rows, a.tau, a.eta_center, a3_expect)}")
        if a.init and any(d.get("kind") == "train" for d in rows):
            check_init(rows)
    print("pre-flight passed")


if __name__ == "__main__":
    main()
