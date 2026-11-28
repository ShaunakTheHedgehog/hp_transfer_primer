"""Choose follow-up runs from a finished sweep (A1 -> A1x/A2/A3, B1 -> B1x/B2/B3, F2eta -> F2x/F2seeds).

Rules (plan Sec. 3):
  A1x / B1x  if a (scheme, size)'s best eta sits on the edge of the grid, add the next grid point beyond it.
  A2 / B2    seeds 1 and 2 at the best eta and its two neighbours, for every (scheme, size) in the sweep.
  A3         L = 128: eta*(L_base) (needed for Fig. 3 panel 4) plus a bracket {r-1, r, r+1} around the eta*
             extrapolated from a linear fit of log2 eta*(L) vs log2 L over L in {8, 16, 32, 64}; seed 0.
  B3         top rung (512, 16), same rule as A3 with the B1 rungs.
  F2x, F2seeds   same rules as A1x and A2, for the Fig. 2 ladder (all depths up to 128 are in the sweep).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _best(df_cell: pd.DataFrame):
    """(sorted log2 eta grid, mean val loss per eta with diverged = +inf, argmin index)."""
    g = df_cell.assign(v=np.where(df_cell.diverged, np.inf, df_cell.val_loss)) \
               .groupby(np.round(np.log2(df_cell.eta), 3)).v.mean().sort_index()
    return g.index.values, g.values, int(np.argmin(g.values))


def fitted_opt(x, y, i):
    """Parabola in log2 eta through the argmin and its neighbours; edge -> the edge point."""
    if i == 0 or i == len(x) - 1 or not np.all(np.isfinite(y[i - 1:i + 2])):
        return float(x[i])
    a, b, _ = np.polyfit(x[i - 1:i + 2], y[i - 1:i + 2], 2)
    return float(-b / (2 * a)) if a > 0 else float(x[i])


def _cells(df, ladder):
    key = ["scheme", "L"] if ladder == "A" else ["scheme", "N", "L"]
    base = df[df.notes.str.contains("shared_base", na=False)]
    rest = df[~df.notes.str.contains("shared_base", na=False)]
    cells = {}
    for k, g in rest.groupby(key):
        cells[k if isinstance(k, tuple) else (k,)] = g
    # replicate the shared base rows for every scheme; merge (not overwrite) with any untagged rows at that size
    schemes = sorted(rest.scheme.unique())
    if len(base):
        for s in schemes:
            k = (s,) + tuple(base.iloc[0][c] for c in key[1:])
            b = base.assign(scheme=s)
            cells[k] = pd.concat([cells[k], b], ignore_index=True) if k in cells else b
    return key, cells


def _is_base(g) -> bool:
    return g.notes.str.contains("shared_base", na=False).any()


def followups(phase, results_path, train_cfg, *, A_KW, B_KW, A_N, B_RUNGS, ETA_GRID, F2_KW=None):
    if results_path is None:
        raise SystemExit(f"{phase} needs --from <collected sweep parquet>")
    df = pd.read_parquet(results_path)
    if "notes" in df:                                   # follow-ups are about the eta row only
        df = df[~df.notes.str.contains("sigma_row", na=False)]
    ladder = "B" if phase.startswith("B") else "A"      # F2 cells are keyed like Ladder A: (scheme, L)
    kw = B_KW if ladder == "B" else (F2_KW if phase.startswith("F2") else A_KW)
    key, cells = _cells(df, ladder)
    step = 1.0
    out = []

    def size_of(k):
        return (A_N, k[-1]) if ladder == "A" else (k[1], k[2])

    if phase in ("A1x", "B1x", "F2x"):
        for k, g in cells.items():
            base = _is_base(g)
            if base and k[0] != "mup":
                continue                         # the shared base size is extended once (scheme label "mup")
            x, y, i = _best(g)
            if i in (0, len(x) - 1):
                e = x[i] - step if i == 0 else x[i] + step
                if any(np.isclose(e, x)):
                    continue
                N, L = size_of(k)
                d = train_cfg(phase, k[0], N, L, 2.0 ** e, 0, **kw)
                if base:
                    d["notes"] += ";shared_base"
                out.append(d)
        return out

    if phase in ("A2", "B2", "F2seeds"):
        for k, g in cells.items():
            if _is_base(g) and k[0] != "mup":
                continue                         # base runs once (scheme label "mup")
            x, y, i = _best(g)
            lo = int(np.clip(i - 1, 0, max(0, len(x) - 3)))      # 3 nearest grid points, also at an edge
            hi = lo + 3
            N, L = size_of(k)
            for e in x[lo:hi]:
                for seed in (1, 2):
                    d = train_cfg(phase, k[0], N, L, 2.0 ** float(e), seed, **kw)
                    if _is_base(g):
                        d["notes"] += ";shared_base"
                    out.append(d)
        return out

    if phase in ("A3", "B3"):
        base_k = next(k for k, g in cells.items() if _is_base(g))
        xb, yb, ib = _best(cells[base_k])
        eta_base_star = float(xb[ib])
        target = (A_N, 128) if ladder == "A" else B_RUNGS[-1]
        for s in sorted({k[0] for k in cells}):
            pts = []
            for k, g in cells.items():
                if k[0] != s:
                    continue
                N, L = size_of(k)
                if L >= 8:
                    x, y, i = _best(g)
                    pts.append((math.log2(L), fitted_opt(x, y, i)))
            if len(pts) >= 2:
                a, b = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
                r = round(a * math.log2(target[1]) + b)
            else:
                r = round(eta_base_star)
            etas = sorted({eta_base_star, r - 1.0, float(r), r + 1.0})
            for e in etas:
                out.append(train_cfg(phase, s, target[0], target[1], 2.0 ** e, 0, **kw))
        return out
    raise SystemExit(phase)
