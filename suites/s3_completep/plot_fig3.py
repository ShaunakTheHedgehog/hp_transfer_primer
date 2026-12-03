"""Fig. 3 replica (Dey et al. 2025) from collected sweep results.

    python suites/s3_completep/plot_fig3.py results/s3/A1.parquet results/s3/A2.parquet results/s3/A3.parquet \
        --out results/s3/figs/fig3_ladderA.png

Panels 1-3: val loss vs eta, one curve per depth (mean over seeds where several exist, band = min/max).
Panel 4:    val loss at eta*(L_base) vs depth, one line per scheme (the paper's "Loss at optimal eta for L = L_base").
Extra:      eta*(L) = best grid point per scheme, with a bootstrap interval over seeds (flat = transfer), and loss at each
            depth's own best eta vs depth.
Ladder B is plotted the same way with x = rung (N, L).

Fig. 2 (fixed 300M tokens):
    python suites/s3_completep/plot_fig3.py results/s3/F2eta.parquet results/s3/F2seeds.parquet \
        --out results/s3/figs/fig2_top.png --title "..."
    python suites/s3_completep/plot_fig3.py results/s3/F2sigma.parquet --xvar sigma --out results/s3/figs/fig2_bottom.png
(--xvar sigma puts log2 sigma_init on the x-axis and uses only rows tagged "sigma_row"; otherwise those rows
are dropped.)
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABEL = {"sp": "SP", "mup": "SP / µP", "alpha05": "α = 0.5", "completep": "CompleteP (α = 1)"}
CAT = {"sp": "#e34948", "mup": "#eb6834", "alpha05": "#1baf7a", "completep": "#2a78d6"}
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b", "#0a2a52"]
MARK = ["o", "s", "^", "D", "v", "P", "X"]
INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG,
                     "axes.facecolor": BG, "legend.frameon": False, "lines.linewidth": 2})


def load(paths, xvar="eta"):
    df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    df = df[df.kind.fillna("train") == "train"].copy()
    is_sig = df.notes.str.contains("sigma_row", na=False)
    df = (df[is_sig] if xvar == "sigma" else df[~is_sig]).copy()
    df["x"] = np.round(np.log2(df[xvar]), 3)
    df["v"] = np.where(df.diverged, np.inf, df.val_loss)
    # the base size is trained once (scheme label "mup"); replicate it for every scheme in the plot
    base = df[df.notes.str.contains("shared_base", na=False)]
    schemes = sorted(set(df.scheme) | {"mup"}, key=list(LABEL).index)
    rest = df[~df.notes.str.contains("shared_base", na=False)]
    df = pd.concat([rest] + [base.assign(scheme=s) for s in schemes], ignore_index=True)
    df["size"] = list(zip(df.N, df.L))
    return df, [s for s in schemes if s in set(df.scheme)]


def grid_opt(x, y):
    """eta* = the grid point with the lowest (seed-mean) loss; diverged runs count as +inf. No fitting."""
    return float(x[int(np.argmin(y))])


def bootstrap_opt(cell: pd.DataFrame, n_boot=500, rng=None):
    """eta* (log2 grid point) with a 90% interval: resample seeds independently at every eta, take the grid
    argmin again. With one seed per eta the interval collapses to the point."""
    rng = rng or np.random.default_rng(0)
    by = {x: g.v.values for x, g in cell.groupby("x")}
    xs = np.array(sorted(by))
    point = grid_opt(xs, np.array([np.mean(by[x]) for x in xs]))
    boots = []
    for _ in range(n_boot):
        ys = np.array([np.mean(rng.choice(by[x], size=len(by[x]))) for x in xs])
        boots.append(grid_opt(xs, ys))
    return point, np.percentile(boots, 5), np.percentile(boots, 95)


def plot(df, schemes, out, title, xvar="eta", gap_ref=None):
    sym = "η" if xvar == "eta" else "σ_init"
    sizes = sorted(df["size"].unique(), key=lambda s: (s[1], s[0]))
    cols = RAMP[-len(sizes):] if len(sizes) <= len(RAMP) else RAMP
    nP = len(schemes)
    nX = 3 if gap_ref else 2
    fig, axes = plt.subplots(1, nP + nX, figsize=(3.3 * (nP + nX), 3.2),
                             gridspec_kw=dict(width_ratios=[1] * nP + [0.9] * nX))
    fin = df.v[np.isfinite(df.v)]
    best_per_cell = df.groupby(["scheme", "size", "x"]).v.mean().groupby(["scheme", "size"]).min()
    ylo, yhi = fin.min() - 0.03, best_per_cell[np.isfinite(best_per_cell)].max() + 0.6
    base_size = sizes[0]
    base = df[df["size"] == base_size].groupby("x").v.mean()
    x_base_star = float(base.idxmin())
    opt = {}
    for ax, s in zip(axes, schemes):
        for sz, c, m in zip(sizes, cols, MARK):
            cell = df[(df.scheme == s) & (df["size"] == sz)]
            if cell.empty:
                continue
            g = cell.groupby("x").v
            mean, lo, hi = g.mean(), g.min(), g.max()
            x = mean.index.values
            y = mean.values
            lab = f"L = {sz[1]}" if len({z[0] for z in sizes}) == 1 else f"N={sz[0]}, L={sz[1]}"
            ax.fill_between(x, np.clip(lo.values, None, yhi), np.clip(hi.values, None, yhi), color=c, alpha=0.15,
                            lw=0)
            ax.plot(x, np.clip(y, None, yhi), color=c, marker=m, ms=3.8, label=lab)
            bad = ~np.isfinite(y) | (y > yhi)
            ax.plot(x[bad], np.full(bad.sum(), yhi), ls="none", marker="x", ms=6, color=c, mew=1.6)
            opt[(s, sz)] = bootstrap_opt(cell) if np.isfinite(y).any() else (np.nan, np.nan, np.nan)
            p = opt[(s, sz)][0]
            if np.isfinite(p):                       # star = the lowest grid point itself
                ax.plot([p], [y[np.isclose(x, p)][0]], marker="*", ms=11, color=c, mec=BG, mew=0.8, zorder=5)
        ax.axvline(x_base_star, color=INK2, lw=0.8, ls=":")
        ax.set_title(LABEL[s], color=INK, fontsize=10)
        ax.set_xlabel(f"log2 {sym}")
        ax.set_ylim(ylo, yhi)
    axes[0].set_ylabel("validation loss (nats / token)")
    axes[min(1, nP - 1)].legend(fontsize=7, loc="upper center", ncol=2, handlelength=1.4)   # middle panel: emptiest top

    # panel 4: loss at eta*(L_base) vs depth  (+ dashed: loss at each depth's own best eta)
    ax = axes[nP]
    for s in schemes:
        xs, at_base, at_own = [], [], []
        for sz in sizes:
            cell = df[(df.scheme == s) & (df["size"] == sz)].groupby("x").v.mean()
            if cell.empty:
                continue
            xs.append(np.log2(sz[1]))
            at_base.append(cell.get(x_base_star, np.nan))
            at_own.append(cell.min())
        ax.plot(xs, at_base, color=CAT[s], marker="o", ms=4, label=LABEL[s].split(" (")[0])
        ax.plot(xs, at_own, color=CAT[s], ls="--", lw=1.2, alpha=0.8)
    ax.set_xticks([np.log2(sz[1]) for sz in sizes], [str(sz[1]) for sz in sizes])
    ax.set_xlabel("depth L")
    ax.set_title(f"loss at {sym}*(L_base)  (dashed: own best {sym})", color=INK, fontsize=9)
    ax.legend(fontsize=7)

    if gap_ref:
        # extra: panel 4 as a difference to one reference scheme, so gaps of a few hundredths of a nat are visible
        ax = axes[nP + 1]
        ref = {sz: df[(df.scheme == gap_ref) & (df["size"] == sz)].groupby("x").v.mean() for sz in sizes}
        for s in schemes:
            if s == gap_ref:
                continue
            xs, d_base, d_own = [], [], []
            for sz in sizes:
                cell = df[(df.scheme == s) & (df["size"] == sz)].groupby("x").v.mean()
                if cell.empty or ref[sz].empty:
                    continue
                xs.append(np.log2(sz[1]))
                d_base.append(cell.get(x_base_star, np.nan) - ref[sz].get(x_base_star, np.nan))
                d_own.append(cell.min() - ref[sz].min())
            ax.plot(xs, d_base, color=CAT[s], marker="o", ms=4, label=LABEL[s].split(" (")[0])
            ax.plot(xs, d_own, color=CAT[s], ls="--", lw=1.2, alpha=0.8)
        ax.axhline(0, color=CAT[gap_ref], lw=1.2)
        ax.set_xticks([np.log2(sz[1]) for sz in sizes], [str(sz[1]) for sz in sizes])
        ax.set_xlabel("depth L")
        ax.set_ylabel(f"loss minus {LABEL[gap_ref].split(' (')[0]} (nats)")
        ax.set_title(f"gap to {LABEL[gap_ref].split(' (')[0]}  (dashed: own best {sym})", color=INK, fontsize=9)
        ax.legend(fontsize=7)

    # extra: eta*(L) with bootstrap CI
    ax = axes[-1]
    for j, s in enumerate(schemes):
        pts = [(np.log2(sz[1]) + 0.05 * (j - 1), *opt[(s, sz)]) for sz in sizes if (s, sz) in opt]
        if not pts:
            continue
        xx, pp, lo, hi = map(np.array, zip(*pts))
        ax.errorbar(xx, pp, yerr=[pp - lo, hi - pp], color=CAT[s], marker="o", ms=4, capsize=2,
                    label=LABEL[s].split(" (")[0])
    ax.set_xticks([np.log2(sz[1]) for sz in sizes], [str(sz[1]) for sz in sizes])
    ax.set_xlabel("depth L")
    ax.set_ylabel(f"log2 {sym}* (best grid point)")
    ax.set_title(f"{sym}* vs depth (flat = transfer)", color=INK, fontsize=9)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    tab = pd.DataFrame({k: v for k, v in opt.items()}, index=[f"{xvar}*", "lo", "hi"]).T
    print(f"wrote {out}\n{tab.round(2).to_string()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="LR transfer across depth at 20 tokens/param (cf. CompleteP Fig. 3)")
    ap.add_argument("--xvar", default="eta", choices=["eta", "sigma"])
    ap.add_argument("--gap", default=None, choices=list(LABEL),
                    help="add a panel: loss minus this scheme's, at eta*(L_base) and at each own best (Fig. 3 extra)")
    a = ap.parse_args()
    df, schemes = load(a.results, a.xvar)
    plot(df, schemes, a.out, a.title, a.xvar, gap_ref=a.gap)


if __name__ == "__main__":
    main()
