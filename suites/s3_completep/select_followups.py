"""Choose follow-up runs from a finished sweep (A1 -> A1x/A2/A3, B1 -> B1x/B2/B3, F2eta -> F2x/F2seeds).

Rules (plan Sec. 3):
  A1x / B1x  if a (scheme, size)'s best eta sits on the edge of the grid, add the next grid point beyond it.
  A2 / B2    seeds 1 and 2 at the best eta and its two neighbours, for every (scheme, size) in the sweep.
  A3         L = 128: eta*(L_base) (needed for Fig. 3 panel 4) plus a bracket around the eta* extrapolated from
             a linear fit of log2 eta*(L) vs log2 L over L in {8, 16, 32, 64}; seed 0. See a3_etas for the rule
             (decided 2026-12-01): {r-1, r, r+1} for the rounded prediction r, the four nearest grid points when the
             prediction is a half-integer, and the octave neighbours of the parabola-vertex prediction's nearest
             grid point.
  A3x        from A3: for each scheme, add any missing octave neighbour of its best point at L = 128.
  Ladder A follow-ups inherit tau_EMA from the sweep they are chosen from (it must be a single value there), and
  write it explicitly into every config.
  B3         top rung (512, 16), same rule as A3 with the B1 rungs.
  F2x, F2seeds   same rules as A1x and A2, for the Fig. 2 ladder (all depths up to 128 are in the sweep).
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd


def _best(df_cell: pd.DataFrame):
    """(sorted log2 eta grid, mean val loss per eta with diverged = +inf, argmin index)."""
    g = df_cell.assign(v=np.where(df_cell.diverged, np.inf, df_cell.val_loss)) \
               .groupby(np.round(np.log2(df_cell.eta), 3)).v.mean().sort_index()
    return g.index.values, g.values, int(np.argmin(g.values))


def best_grid(x, y, i):
    """eta* = the best grid point (no fitting; decided 2026-11-28)."""
    return float(x[i])


def vertex(x, y, i) -> float:
    """log2 eta at the vertex of the parabola through the best grid point and its two neighbours (a sub-grid
    estimate of eta*); the grid point itself when it sits on an edge, a neighbour is not finite, or the three points
    are not convex. Used only to widen the A3 bracket, never as the reported eta*."""
    if i == 0 or i == len(x) - 1 or not np.all(np.isfinite(y[i - 1:i + 2])):
        return float(x[i])
    h = x[i + 1] - x[i]
    if not np.isclose(x[i] - x[i - 1], h):
        return float(x[i])
    ym, y0, yp = y[i - 1], y[i], y[i + 1]
    curv = ym - 2 * y0 + yp
    if curv <= 0:
        return float(x[i])
    return float(x[i] + 0.5 * h * (ym - yp) / curv)


def _line_at(pts, x_target) -> float:
    a, b = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
    return float(a * x_target + b)


def a3_etas(pred: float, pred_vertex: float | None, base: float, tol: float = 1e-9) -> list[float]:
    """The A3 / B3 log2-eta set for one scheme (decided with the user 2026-12-01).

    pred         straight-line extrapolation of the grid eta*(L) to the target depth.
    pred_vertex  the same extrapolation of the parabola-vertex eta*(L) (or None to skip this part).
    base         log2 eta*(L_base), always run (Fig. 3 panel 4).
    Rules:  (1) pred within tol of a half-integer h + 0.5 -> the four nearest grid points h-1, h, h+1, h+2;
                otherwise r = nearest integer and {r-1, r, r+1}.
            (2) n = grid point nearest pred_vertex; add n-1, n, n+1 (so the likely best point has a neighbour on
                each side and A3x is less likely to need a second round).
            (3) add base."""
    h = math.floor(pred)
    if abs(pred - (h + 0.5)) <= tol:
        etas = {h - 1.0, float(h), h + 1.0, h + 2.0}
    else:
        r = math.floor(pred + 0.5)
        etas = {r - 1.0, float(r), r + 1.0}
    if pred_vertex is not None:
        n = math.floor(pred_vertex + 0.5)
        etas |= {n - 1.0, float(n), n + 1.0}
    etas.add(float(base))
    return sorted(etas)


def _key(k) -> tuple:
    """Plain Python ints in cell keys: NumPy integers would reach the JSON configs and break json.dumps."""
    k = k if isinstance(k, tuple) else (k,)
    return tuple(int(x) if isinstance(x, np.integer) else x for x in k)


def _cells(df, ladder):
    key = ["scheme", "L"] if ladder == "A" else ["scheme", "N", "L"]
    base = df[df.notes.str.contains("shared_base", na=False)]
    rest = df[~df.notes.str.contains("shared_base", na=False)]
    cells = {}
    for k, g in rest.groupby(key):
        cells[_key(k)] = g
    # replicate the shared base rows for every scheme; merge (not overwrite) with any untagged rows at that size
    schemes = sorted(rest.scheme.unique())
    if len(base):
        for s in schemes:
            k = _key((s,) + tuple(base.iloc[0][c] for c in key[1:]))
            b = base.assign(scheme=s)
            cells[k] = pd.concat([cells[k], b], ignore_index=True) if k in cells else b
    return key, cells


# edge extensions that belong to a collected sweep: read together with it (same folder), so a follow-up of a
# follow-up sees every point already run, and A3 / A2 see A1x's extra points (audit 2026-11-29, finding 5)
EXTENSION_OF = {"A1x": "A1x", "A2": "A1x", "A3": "A1x", "A3x": "A3x", "B1x": "B1x", "B2": "B1x", "B3": "B1x",
                "F2x": "F2x", "F2seeds": "F2x"}


def read_sweep(path, phase) -> pd.DataFrame:
    df = pd.read_parquet(path)
    ext = EXTENSION_OF.get(phase)
    if ext:
        p = os.path.join(os.path.dirname(os.path.abspath(path)), f"{ext}.parquet")
        if os.path.exists(p) and os.path.abspath(p) != os.path.abspath(path):
            print(f"[{phase}] also reading {p}")
            df = pd.concat([df, pd.read_parquet(p)], ignore_index=True)
    if "kind" in df:
        df = df[df.kind.fillna("train") == "train"]
    return df


def sweep_tau(df) -> float | None:
    """The single tau_EMA of a Ladder A sweep (None = no weight decay); refuses a mixture."""
    t = {None if (v is None or v != v or v <= 0) else float(f"{float(v):.6g}") for v in df.tau_ema}
    if len(t) != 1:
        raise SystemExit(f"sweep has several tau_EMA values {sorted(t, key=str)}: cannot choose one")
    return t.pop()


def _is_base(g) -> bool:
    return g.notes.str.contains("shared_base", na=False).any()


def followups(phase, results_path, train_cfg, *, A_KW, B_KW, A_N, B_RUNGS, ETA_GRID, F2_KW=None):
    if results_path is None:
        raise SystemExit(f"{phase} needs --from <collected sweep parquet>")
    df = read_sweep(results_path, phase)
    if "notes" in df:                                   # follow-ups are about the eta row only
        df = df[~df.notes.str.contains("sigma_row", na=False)]
    ladder = "B" if phase.startswith("B") else "A"      # F2 cells are keyed like Ladder A: (scheme, L)
    kw = B_KW if ladder == "B" else (F2_KW if phase.startswith("F2") else A_KW)
    if phase in ("A1x", "A2", "A3", "A3x"):
        kw = dict(kw, tau_ema=sweep_tau(df))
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

    if phase == "A3x":
        for k, g in cells.items():
            x, y, i = _best(g)
            N, L = size_of(k)
            for e in (x[i] - step, x[i] + step):
                if not any(np.isclose(e, x)):
                    out.append(train_cfg(phase, k[0], N, L, 2.0 ** float(e), 0, **kw))
        return out

    if phase in ("A3", "B3"):
        base_k = next(k for k, g in cells.items() if _is_base(g))
        xb, yb, ib = _best(cells[base_k])
        eta_base_star = float(xb[ib])
        target = (A_N, 128) if ladder == "A" else B_RUNGS[-1]
        for s in sorted({k[0] for k in cells}):
            pts, vpts = [], []
            for k, g in cells.items():
                if k[0] != s:
                    continue
                N, L = size_of(k)
                if L >= 8:
                    x, y, i = _best(g)
                    pts.append((math.log2(L), best_grid(x, y, i)))
                    vpts.append((math.log2(L), vertex(x, y, i)))
            if len(pts) >= 2:
                xt = math.log2(target[1])
                pred, pred_v = _line_at(pts, xt), _line_at(vpts, xt)
            else:
                pred, pred_v = eta_base_star, None
            etas = a3_etas(pred, pred_v, eta_base_star)
            print(f"[{phase}] {s}: line {pred:+.3f}, vertex line "
                  f"{'-' if pred_v is None else f'{pred_v:+.3f}'} -> log2 eta {etas}")
            for e in etas:
                out.append(train_cfg(phase, s, target[0], target[1], 2.0 ** e, 0, **kw))
        return out
    raise SystemExit(phase)
