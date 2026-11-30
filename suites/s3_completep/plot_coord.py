"""Fig. 7 replica (coordinate check) + per-block laziness rows, from collected coordcheck results.

    python suites/s3_completep/plot_coord.py results/s3/A0.parquet --out results/s3/figs/fig7_coord.png \
        [--blocks results/s3/A0_blocks.parquet] [--x N] [--eta -5]

--x N plots against width instead of depth (width sweeps); --eta keeps one learning rate (log2) when a file
holds several; --blocks adds the E2 figure (per-block Desideratum-2 share and Eq. 4 laziness ratio).

Row 1 is the paper's Fig. 7: ||h_L^t - h_L^1||_F vs depth, one line per step t = 2..10.
Rows 2-4 are extras: RMS(h_L^t - h_L^0), RMS(logits^t - logits^0), and the per-block MLP branch change before
the m_L^-alpha multiplier (complete vs lazy feature learning).
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_fig3 import BG, INK, INK2, LABEL  # noqa: E402  (same folder)

STEP_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#5598e7", "#3987e5", "#256abf", "#184f95", "#0d366b"]
ROWS = [("fro_h_vs_1", "‖h_L^t − h_L^1‖_F  (Fig. 7)", range(2, 11)),
        ("rms_dh", "RMS(h_L^t − h_L^0)  (per coordinate)", range(1, 11)),
        ("rms_dlogits", "RMS(logits^t − logits^0)", range(1, 11)),
        ("rms_dmlp", "per-block Δ MLP branch\n(before m_L^−α), mean", range(1, 11))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--x", default="L", choices=["L", "N"])
    ap.add_argument("--eta", type=float, default=None, help="keep only this log2 eta")
    ap.add_argument("--blocks", default=None)
    a = ap.parse_args()
    df = pd.concat([pd.read_parquet(p) for p in a.results], ignore_index=True)
    if a.eta is not None:
        df = df[np.isclose(np.log2(df.eta), a.eta)]
    elif df.eta.nunique() > 1:
        raise SystemExit(f"results hold several learning rates {sorted(np.log2(df.eta.unique()))}: pick one with --eta")
    X = a.x
    other = "N" if X == "L" else "L"
    if df[other].nunique() > 1:
        raise SystemExit(f"results vary {other} as well as {X}; filter them first")
    schemes = [s for s in LABEL if s in set(df.scheme)]
    title_of = dict(LABEL, mup="µP") if "sp" in schemes else LABEL   # "SP / µP" only means µP at m_N = 1
    Ls = sorted(df[X].unique())
    fig, axes = plt.subplots(len(ROWS), len(schemes), figsize=(3.4 * len(schemes), 2.5 * len(ROWS)),
                             sharex=True, sharey="row", squeeze=False)
    g = df.groupby(["scheme", "step", X])
    m, lo, hi = g.mean(numeric_only=True), g.min(numeric_only=True), g.max(numeric_only=True)
    for j, s in enumerate(schemes):
        for i, (q, lab, steps) in enumerate(ROWS):
            ax = axes[i, j]
            steps = list(steps)
            cols = STEP_RAMP[-len(steps):]
            for t, c in zip(steps, cols):
                if (s, t) not in m.index.droplevel(2):
                    continue
                y = m.loc[(s, t), q]
                x = np.log2(y.index.values)
                ax.fill_between(x, lo.loc[(s, t), q], hi.loc[(s, t), q], color=c, alpha=0.15, lw=0)
                ax.plot(x, y.values, color=c, marker="o", ms=3, lw=1.6, label=f"t = {t}")
            ax.set_yscale("log")
            if i == 0:
                ax.set_title(title_of[s], color=INK, fontsize=10)
            if j == 0:
                ax.set_ylabel(lab, fontsize=8)
            if i == len(ROWS) - 1:
                ax.set_xticks(np.log2(Ls), [str(L) for L in Ls])
                ax.set_xlabel("depth L" if X == "L" else "width N")
        axes[0, 0].legend(fontsize=6, ncol=3)
    r = df.iloc[0]
    fixed = f"N = {r.N}" if X == "L" else f"L = {r.L}"
    bs = sorted(df.batch.unique())                       # Ladder A gates use each depth's own Eq. 46 batch
    btxt = f"B = {bs[0]}" if len(bs) == 1 else f"B = Eq. 46 per depth ({bs[0]}..{bs[-1]})"
    fig.suptitle(f"Coordinate check (cf. CompleteP Fig. 7): {fixed}, σ = {r.sigma}, η = 2^{np.log2(r.eta):.0f}, "
                 f"{btxt}, {df.seed.nunique()} seeds (band = min/max)", color=INK, fontsize=10, x=0.01,
                 ha="left")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=170)
    print("wrote", a.out)
    if a.blocks:
        plot_blocks(pd.read_parquet(a.blocks), a.out.replace(".png", "_blocks.png"), a.eta, X)


def plot_blocks(b, out, eta=None, X="L"):
    """E2: per-block share of the update (L x d2_rms vs l/L, one curve per size) and the Eq. 4 laziness ratio
    vs size (X = L for depth sweeps, N for width sweeps)."""
    if eta is not None:
        b = b[np.isclose(np.log2(b.eta), eta)]
    elif b.eta.nunique() > 1:
        raise SystemExit("per-block results hold several learning rates: pick one with --eta")
    schemes = [s for s in LABEL if s in set(b.scheme)]
    sizes = sorted(b[X].unique())
    fig, axes = plt.subplots(2, len(schemes), figsize=(3.4 * len(schemes), 5.2), squeeze=False, sharey="row")
    for j, s in enumerate(schemes):
        ax = axes[0, j]
        for v, c in zip(sizes, STEP_RAMP[-len(sizes):]):
            cell = b[(b.scheme == s) & (b[X] == v)]
            L = int(cell.L.iloc[0])
            g = cell.groupby("block").d2_rms.mean()
            ax.plot((g.index.values + 0.5) / L, L * g.values, color=c, lw=1.4, label=f"{X} = {v}")
        ax.set_yscale("log")
        ax.set_title(LABEL[s], color=INK, fontsize=10)
        ax.set_xlabel("relative depth ℓ / L")
        ax = axes[1, j]
        g = b[b.scheme == s].groupby([X, "seed"]).lazy.median().groupby(X)
        m, lo, hi = g.mean(), g.min(), g.max()
        ax.fill_between(np.log2(m.index.values), lo.values, hi.values, color=STEP_RAMP[-3], alpha=0.2, lw=0)
        ax.plot(np.log2(m.index.values), m.values, color=STEP_RAMP[-3], marker="o", ms=3)
        ax.set_yscale("log")
        ax.set_xticks(np.log2(sizes), [str(v) for v in sizes])
        ax.set_xlabel("depth L" if X == "L" else "width N")
    axes[0, 0].set_ylabel("L × RMS(block's own update)\n(Desideratum 2: flat in L)", fontsize=8)
    axes[1, 0].set_ylabel("laziness ratio (Eq. 4),\nmedian over blocks", fontsize=8)
    axes[0, 0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    print("wrote", out)


if __name__ == "__main__":
    main()
