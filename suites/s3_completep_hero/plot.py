"""Figures for the CompleteP hero ladder (reads results/completep_hero/*.jsonl)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results", "completep_hero")
FIG = os.path.join(RES, "figs")

RAMP4 = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]          # ordinal blue, validated
# 6 single-hue steps can't all clear the adjacent-lightness check, so depth also gets a marker shape
RAMP6 = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
CAT = {"mup": "#eb6834", "alpha05": "#1baf7a", "completep": "#2a78d6"}
NAME = {"sp": "SP", "mup": "SP / µP  (N = N_base)", "alpha05": "α = 0.5", "completep": "CompleteP (α = 1)"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb", "legend.frameon": False, "lines.linewidth": 2,
})


def ramp(n):
    return RAMP4 if n <= 4 else RAMP6[-n:]


def argmin_fit(x, y):
    """Parabola through the grid minimum and its two neighbours (x in log2 units)."""
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return np.nan, np.nan
    i = int(np.argmin(y))
    if i == 0 or i == len(x) - 1:
        return x[i], y[i]
    a, b, c = np.polyfit(x[i - 1 : i + 2], y[i - 1 : i + 2], 2)
    xs = -b / (2 * a)
    return xs, np.polyval([a, b, c], xs)


def sweep_figure(tag, hp, xlabel, title, out):
    path = os.path.join(RES, f"{tag}.jsonl")
    if not os.path.exists(path):
        print("missing", path)
        return
    d = pd.read_json(path, lines=True)
    d["x"] = np.log2(d[hp])
    d.loc[d.diverged, "val_loss"] = np.nan
    params = [p for p in ["sp", "mup", "alpha05", "completep"] if p in set(d.param)]
    depths = sorted(d.L.unique())
    cols = ramp(len(depths))
    fig, axes = plt.subplots(1, len(params) + 1, figsize=(3.3 * (len(params) + 1), 3.1),
                             gridspec_kw=dict(width_ratios=[1] * len(params) + [0.85]))
    finite = d.val_loss[np.isfinite(d.val_loss)]
    best = d.groupby(["param", "L"]).val_loss.min()
    ylo, yhi = finite.min() - 0.03, best.max() + 0.45
    opt = {}
    for ax, p in zip(axes, params):
        for L, col, mk in zip(depths, cols, MARKERS):
            s = d[(d.param == p) & (d.L == L)].groupby("x").val_loss.mean().sort_index()
            x, y = s.index.values, s.values
            ax.plot(x, np.clip(y, None, yhi), color=col, marker=mk, ms=3.8, label=f"L = {L}")
            bad = ~np.isfinite(y) | (y > yhi)
            ax.plot(x[bad], np.full(bad.sum(), yhi), ls="none", marker="x", ms=6, color=col, mew=1.6)
            xs, ys = argmin_fit(x, y)
            opt[(p, L)] = xs
            ax.plot([xs], [ys], marker="*", ms=11, color=col, mec="#fcfcfb", mew=0.8, zorder=5)
        ax.set_title(NAME[p], color=INK, fontsize=10)
        ax.set_xlabel(xlabel)
        ax.set_ylim(ylo, yhi)
    axes[0].set_ylabel("val loss (nats / byte)")
    axes[0].legend(loc="upper center", fontsize=8, handlelength=1.4)
    ax = axes[-1]
    for p in params:
        xs = [opt[(p, L)] for L in depths]
        ax.plot(np.log2(depths), xs, color=CAT[p], marker="o", ms=5, label=NAME[p].split("  ")[0])
    ax.set_xticks(np.log2(depths), [str(L) for L in depths])
    ax.set_xlabel("depth L")
    ax.set_ylabel(f"fitted optimum  ({xlabel.split('(')[0].strip()})")
    ax.set_title("optimum vs depth (flat = transfer)", color=INK, fontsize=10)
    lo = min(v for v in opt.values() if np.isfinite(v)); hi = max(v for v in opt.values() if np.isfinite(v))
    ax.set_ylim(lo - 1.5, hi + 1.5)
    ax.legend(fontsize=8)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("wrote", out)
    print(pd.Series(opt).unstack(0).round(2).to_string())


def coord_figure(out):
    path = os.path.join(RES, "coord2.jsonl")
    if not os.path.exists(path):
        path = os.path.join(RES, "coord.jsonl")
    d = pd.read_json(path, lines=True)
    params = [p for p in ["mup", "alpha05", "completep"] if p in set(d.param)]
    steps = [0, 1, 4, 10]
    rows = [("h_rms", "RMS of final residual stream  h_L"),
            ("dh_rms", "RMS of  h_L(t) − h_L(0)"),
            ("dlogit_rms", "RMS of  logits(t) − logits(0)")]
    if "dbranch_mlp" in d:
        rows += [("dbranch_attn", "per-block Δ attn branch\n(before m_L^−α), mean over blocks"),
                 ("dbranch_mlp", "per-block Δ MLP branch\n(before m_L^−α), mean over blocks")]
    fig, axes = plt.subplots(len(rows), len(params), figsize=(3.3 * len(params), 2.6 * len(rows)),
                             sharex=True, sharey="row")
    g = d.groupby(["param", "step", "L"])
    m, lo, hi = g.mean(numeric_only=True), g.min(numeric_only=True), g.max(numeric_only=True)
    for j, p in enumerate(params):
        for i, (q, lab) in enumerate(rows):
            ax = axes[i, j]
            for t, col in zip(steps, RAMP4):
                if t == 0 and q != "h_rms":
                    continue
                y = m.loc[(p, t), q]
                ax.fill_between(np.log2(y.index), lo.loc[(p, t), q], hi.loc[(p, t), q], color=col, alpha=0.18, lw=0)
                ax.plot(np.log2(y.index), y.values, color=col, marker="o", ms=3.5, label=f"t = {t}")
            ax.set_yscale("log")
            if i == 0:
                ax.set_title(NAME[p], color=INK, fontsize=10)
            if j == 0:
                ax.set_ylabel(lab, fontsize=8)
            if i == len(rows) - 1:
                Ls = sorted(d.L.unique())
                ax.set_xticks(np.log2(Ls), [str(L) for L in Ls])
                ax.set_xlabel("depth L")
    axes[0, 0].legend(fontsize=8, ncol=2)
    lr, sg = d.lr.iloc[0], d.sigma.iloc[0]
    fig.suptitle(f"Coordinate check (cf. CompleteP Fig. 7): N = 64, σ_init = {sg}, η = 2^{np.log2(lr):.0f}, "
                 f"B = 4, mean of {d.seed.nunique()} seeds (band = min/max)", color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    which = sys.argv[1:] or ["lr", "init", "lr_fixedtok", "coord"]
    if "lr" in which:
        sweep_figure("lr", "lr", "log2 η (base LR)",
                     "LR transfer across depth at 20 tokens/param (cf. CompleteP Fig. 3), N = 64, σ = 0.02",
                     os.path.join(FIG, "lr_transfer_20tpp.png"))
    if "init" in which:
        sweep_figure("init", "sigma", "log2 σ_init",
                     "Init-std transfer across depth at 20 tokens/param (cf. CompleteP Fig. 2 bottom), η = 2^-8",
                     os.path.join(FIG, "init_transfer_20tpp.png"))
    if "lr_fixedtok" in which:
        sweep_figure("lr_fixedtok", "lr", "log2 η (base LR)",
                     "LR transfer across depth at a fixed 2M tokens (cf. CompleteP Fig. 2 top), N = 64, σ = 0.02",
                     os.path.join(FIG, "lr_transfer_fixedtok.png"))
    if "coord" in which:
        coord_figure(os.path.join(FIG, "coord_check.png"))
