"""Ladder A diagnostics: tau_EMA tuning (AT0), tau transfer (AT1), gradient noise scale and clipping (A1, A3).

    python suites/s3_completep/plot_tau.py at0   results/della_collected/AT0.parquet [AT0x.parquet] --out figs/AT0_tau.png
    python suites/s3_completep/plot_tau.py at1   AT1.parquet --base AT0.parquet --out figs/AT1_tau.png
    python suites/s3_completep/plot_tau.py noise A1.parquet [A3.parquet] --out figs/A1_noise.png

at0    heat map of final val loss over (log10 tau, log2 eta), with the no-weight-decay row below a gap; the star marks
       the chosen (tau*, eta*_base) (same rule as make_configs.select_tau_eta), and a side panel shows the best loss
       over eta for each tau.
at1    val loss vs tau at eta*_base, one panel per depth (L = 2 from AT0, then 16, 32), one line per scheme.
noise  left: critical-batch estimate vs depth at eta*_base, per scheme (hptp.train.noise_bcrit: per-tenth B_simple
       weighted by each tenth's share of the minimum step count, as in the recipe's A1 batch check), with Eq. 46's B;
       an open marker means at least one tenth's estimate failed (|G|^2 or tr Sigma <= 0) and was dropped;
       middle: B_simple over training (each tenth) per depth, CompleteP at eta*_base (gaps = failed tenths);
       right: fraction of clipped steps vs depth at eta*_base.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from plot_fig3 import BG, CAT, INK, INK2, LABEL, RAMP  # noqa: E402  (shared style)
import make_configs as mc  # noqa: E402


def _load(paths, ext=None):
    """Concatenate the given parquets; with `ext` (e.g. "AT0x"), also the extension next to the first one, exactly as
    make_configs reads it. Duplicate run ids are kept once."""
    parts = [mc._read_with_ext(paths[0], ext)] if ext else [pd.read_parquet(paths[0])]
    df = pd.concat(parts + [pd.read_parquet(p) for p in paths[1:]], ignore_index=True)
    if "run_id" in df:
        df = df.drop_duplicates("run_id")
    df = df[df.kind.fillna("train") == "train"].copy()
    df["v"] = np.where(df.diverged, np.inf, df.val_loss)
    df["lg"] = np.round(np.log2(df.eta), 3)
    df["tk"] = [mc._tau_key(t) for t in df.tau_ema]
    return df


def _save(fig, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"wrote {out}")


def plot_at0(paths, out):
    df = _load(paths, ext="AT0x")          # the heat map and the star use the same rows (audit 2026-11-29, finding 6)
    tab = df.groupby(["tk", "lg"]).v.mean().unstack("lg")
    taus = [t for t in tab.index if t > 0]
    etas = list(tab.columns)
    has_nowd = 0.0 in tab.index
    M = tab.loc[taus].values
    fin = M[np.isfinite(M)]
    vmin, vmax = fin.min(), min(fin.min() + 0.3, fin.max())
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
    rows = [*taus] + ([None, 0.0] if has_nowd else [])                     # None = visual gap
    img = np.full((len(rows), len(etas)), np.nan)
    for i, t in enumerate(rows):
        if t is not None:
            img[i] = tab.loc[t].values
    im = ax.imshow(np.clip(img, None, vmax), aspect="auto", origin="lower", cmap="viridis_r", vmin=vmin, vmax=vmax)
    for i, t in enumerate(rows):
        for j in range(len(etas)):
            if t is None:
                continue
            v = img[i, j]
            lab = "–" if np.isnan(v) else ("div" if not np.isfinite(v) else f"{v:.3f}")   # – = not run
            ax.text(j, i, lab, ha="center", va="center", fontsize=6.5,
                    color=INK if (np.isfinite(v) and v < (vmin + vmax) / 2) else "white")   # viridis_r: low = light
    ax.set_xticks(range(len(etas)), [f"{e:g}" for e in etas])
    ax.set_yticks([i for i, t in enumerate(rows) if t is not None],
                  [("no WD" if t == 0 else f"{t:.3g}") for t in rows if t is not None])
    ax.set_xlabel("log2 η")
    ax.set_ylabel("τ_EMA")
    ax.grid(False)
    try:
        tau_s, eta_s = mc.select_tau_eta(df, verbose=True)
        i = min(range(len(taus)), key=lambda k: abs(math.log10(taus[k] / tau_s)))
        j = etas.index(round(math.log2(eta_s), 3))
        ax.plot([j + 0.36], [i + 0.3], marker="*", ms=9, color="#f0c419", mec=INK, mew=0.7)   # corner: keeps the number readable
        ttl = f"AT0 (L = 2): τ* = {tau_s:.3g}, η*_base = 2^{math.log2(eta_s):g}"
    except SystemExit as e:
        ttl = f"AT0 (L = 2): {e}"
    ax.set_title(ttl, color=INK, fontsize=9.5)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="final val loss (clipped at best + 0.3)")
    best = tab.loc[taus].min(axis=1)
    ax2.plot(np.log10(taus), best.values, color=CAT["completep"], marker="o", ms=4)
    if has_nowd:
        ax2.axhline(tab.loc[0.0].min(), color=INK2, ls="--", lw=1.2, label="no weight decay")
        ax2.legend(fontsize=7)
    ax2.axvline(math.log10(0.1407), color=INK2, ls=":", lw=0.8)
    ax2.text(math.log10(0.1407), ax2.get_ylim()[1], " paper 0.1407", fontsize=6.5, color=INK2, va="top")
    ax2.set_xlabel("log10 τ_EMA")
    ax2.set_ylabel("best val loss over η")
    ax2.set_title("loss at each τ's best η", color=INK, fontsize=9.5)
    fig.tight_layout()
    _save(fig, out)


def plot_at1(path, base, out):
    df = _load([path])
    eta = sorted(df.lg.unique())
    b = _load([base])
    b = b[(b.lg.isin(eta)) & (b.tk > 0)]
    depths = [2] + sorted(df.L.unique())
    fig, axes = plt.subplots(1, len(depths), figsize=(3.3 * len(depths), 3.2), sharey=False)
    for ax, L in zip(axes, depths):
        if L == 2:
            g = b.groupby("tk").v.mean()
            ax.plot(np.log10(g.index), g.values, color=INK2, marker="o", ms=4, label="all schemes (L = 2)")
        else:
            for s in mc.A_SCHEMES:
                g = df[(df.L == L) & (df.scheme == s)].groupby("tk").v.mean()
                if g.empty:
                    continue
                ax.plot(np.log10(g.index), g.values, color=CAT[s], marker="o", ms=4, label=LABEL[s].split(" (")[0])
                k = int(np.argmin(g.values))
                ax.plot([np.log10(g.index[k])], [g.values[k]], marker="*", ms=11, color=CAT[s], mec=BG)
        ax.set_title(f"L = {L}", color=INK, fontsize=10)
        ax.set_xlabel("log10 τ_EMA")
        ax.legend(fontsize=7)
    axes[0].set_ylabel(f"val loss at η = 2^{eta[0]:g}")
    fig.suptitle("τ transfer across depth (AT1): does τ* move with L?", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, out)


def plot_noise(paths, out):
    from hptp.flops import run_size
    df = _load(paths)
    base = df[df.notes.str.contains("shared_base", na=False)]
    eta_b = float(base.groupby("lg").v.mean().idxmin()) if len(base) else -8.0
    rest = df[~df.notes.str.contains("shared_base", na=False)]
    df = pd.concat([rest] + [base.assign(scheme=s) for s in mc.A_SCHEMES], ignore_index=True)
    depths = sorted(df.L.unique())
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5))
    from hptp.train import noise_bcrit
    tenths = [f"noise_Bsimple_f{10 * k}" for k in range(1, 11)]
    ax = axes[0]
    for s in mc.A_SCHEMES:
        pts = []
        for L in depths:
            c = df[(df.scheme == s) & (df.L == L) & np.isclose(df.lg, eta_b)]
            if c.empty or tenths[0] not in c:
                continue
            r = c.iloc[0]
            est, dropped = noise_bcrit(r[tenths].values.astype(float), run_size(256, L)["batch_size"])
            pts.append((L, est, dropped))
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=CAT[s], lw=1.2, label=LABEL[s].split(" (")[0])
            for L, e, k in pts:
                ax.plot([L], [e], marker="o", ms=5, color=CAT[s], mfc=CAT[s] if k == 0 else BG, mew=1.3,
                        zorder=3 if k else 2)
    ax.plot(depths, [run_size(256, L)["batch_size"] for L in depths], color=INK, ls="--", lw=1.2,
            label="Eq. 46 batch B")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(depths, [str(L) for L in depths])
    ax.set_xlabel("depth L")
    ax.set_ylabel("sequences (of 2048 tokens)")
    ax.set_title(f"critical batch estimate (η = 2^{eta_b:g}; open = a tenth dropped)", color=INK, fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[1]
    cols = RAMP[-len(depths):] if len(depths) <= len(RAMP) else RAMP
    fr = np.arange(10, 101, 10)
    for L, col in zip(depths, cols):
        c = df[(df.scheme == "completep") & (df.L == L) & np.isclose(df.lg, eta_b)]
        if c.empty:
            continue
        ax.plot(fr, [c[f"noise_Bsimple_f{k}"].mean() for k in fr], color=col, marker="o", ms=3, label=f"L = {L}")
    ax.set_yscale("log")
    ax.set_xlabel("% of training")
    ax.set_title(f"B_simple over training (CompleteP, η = 2^{eta_b:g})", color=INK, fontsize=9)
    ax.legend(fontsize=7, ncol=2)
    ax = axes[2]
    for s in mc.A_SCHEMES:
        c = df[(df.scheme == s) & np.isclose(df.lg, eta_b)].groupby("L").frac_clipped.mean()
        if not c.empty:
            ax.plot(c.index, c.values, color=CAT[s], marker="o", ms=4, label=LABEL[s].split(" (")[0])
    ax.set_xscale("log", base=2)
    ax.set_xticks(depths, [str(L) for L in depths])
    ax.set_xlabel("depth L")
    ax.set_ylabel("fraction of steps clipped")
    ax.set_title(f"clipping at 1.0 (η = 2^{eta_b:g})", color=INK, fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["at0", "at1", "noise"])
    ap.add_argument("results", nargs="+")
    ap.add_argument("--base", help="at1: the AT0 parquet (L = 2 reference)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.what == "at0":
        plot_at0(a.results, a.out)
    elif a.what == "at1":
        plot_at1(a.results[0], a.base, a.out)
    else:
        plot_noise(a.results, a.out)


if __name__ == "__main__":
    main()
