"""Regressions for the 2026-11-29 dual audit of the Ladder A code (.audit/20261129-2227/REPORT.md, findings 1-6)."""
import json
import math
import os
import sys
import types

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts")))
import make_configs as mc  # noqa: E402
import preflight_ladderA as pf  # noqa: E402
from hptp import train as tr  # noqa: E402


def _args(**kw):
    return types.SimpleNamespace(from_results=kw.get("from_results"), tau=kw.get("tau"),
                                 eta_center=kw.get("eta_center"))


def _write(tmp_path, phase, cfgs):
    d = tmp_path / "cfg"
    mc.write(phase, cfgs, str(d))
    return str(d)


# ---------------------------------------------------------------- finding 1: the pre-flight must catch violations
@pytest.fixture
def good_dir(tmp_path):
    d = None
    for ph, kw in (("AT0", {}), ("A0", {}), ("A1", dict(tau=0.1)), ("AT1", dict(tau=0.1, eta_center=2.0 ** -8))):
        d = _write(tmp_path, ph, mc.phase_configs(ph, _args(**kw)))
    return d


def _run(d, *phases, tau=None):
    argv = [d, *phases] + (["--tau", str(tau)] if tau is not None else [])
    try:
        pf.main(argv)
        return True
    except SystemExit as e:
        return e.code in (0, None)


def _mutate(d, phase, i, **kv):
    for f in sorted(os.listdir(d)):
        if f.startswith(phase + "_"):
            p = os.path.join(d, f)
            rows = [json.loads(l) for l in open(p)]
            if i < len(rows):
                rows[i].update(kv)
                if kv.get("_drop"):
                    rows.pop(i)
                    rows = [r for r in rows]
                open(p, "w").write("".join(json.dumps({k: v for k, v in r.items() if k != "_drop"}) + "\n"
                                           for r in rows))
                return


def test_preflight_passes_the_generated_configs(good_dir):
    assert _run(good_dir, "AT0", "A0", "A1", "AT1", tau=0.1)


@pytest.mark.parametrize("k,v", [("beta1", 0.8), ("beta2", 0.99), ("eps_base", 1e-8), ("eval_tokens_periodic", 10),
                                 ("d_head", 32), ("n_base", 128), ("l_base", 4), ("vocab_size", 50257),
                                 ("dtype", "fp32"), ("max_steps", 100), ("stop_after_frac", 0.5), ("data_seed", 3),
                                 ("coord_log", False), ("noise_log", False), ("sigma", 0.03), ("seed", 1),
                                 ("grad_clip", None), ("ladder", "B"), ("scheme", "sp"), ("eta", 0.7),
                                 ("tau_ema", 5.0), ("tau_ema", None), ("micro_batch", 5), ("gpu_class", "gpu40"),
                                 ("tokens", 10 ** 8), ("snapshots", "1.0"), ("log_every", 10)])
def test_preflight_rejects_each_violation(good_dir, k, v):
    _mutate(good_dir, "A1", 30, **{k: v})
    assert not _run(good_dir, "A1", tau=0.1)


def test_preflight_rejects_wrong_tau_and_missing_runs(good_dir):
    assert not _run(good_dir, "A1", tau=0.178)                     # configs carry 0.1, AT0 said otherwise
    _mutate(good_dir, "AT0", 3, _drop=True)
    assert not _run(good_dir, "AT0")


@pytest.mark.parametrize("k,v", [("seed", 7), ("sigma", 0.05), ("micro", 5), ("eps_base", 1e-8), ("scheme", "sp"),
                                 ("d_head", 32), ("dtype", "fp32"), ("lam", 0.5), ("steps", 20), ("eta", 0.01)])
def test_preflight_rejects_coord_violations(good_dir, k, v):
    _mutate(good_dir, "A0", 5, **{k: v})
    assert not _run(good_dir, "A0")


def test_preflight_rejects_missing_coord_run(good_dir):
    _mutate(good_dir, "A0", 0, _drop=True)
    assert not _run(good_dir, "A0")


# ---------------------------------------------------------------- finding 2: follow-ups with the shared base
def _sweep(tmp_path, phase, base_best=-4, name=None):
    rows = []
    for L in (2, 4, 8, 16, 32, 64):
        for s in (("mup",) if L == 2 else mc.A_SCHEMES):
            for e in range(-11, -3):
                best = base_best if L == 2 else -8
                rows.append(dict(phase=phase, scheme=s, N=256, L=np.int64(L), eta=2.0 ** e, seed=0, tau_ema=0.1,
                                 val_loss=3.0 + 0.05 * (e - best) ** 2, diverged=False, kind="train",
                                 notes="est_a100_h=1" + (";shared_base" if L == 2 else "")))
    p = tmp_path / (name or f"{phase}.parquet")
    pd.DataFrame(rows).to_parquet(p)
    return str(p)


@pytest.mark.parametrize("phase", ["A1x", "A2", "A3"])
def test_followups_with_shared_base_write_json(tmp_path, phase):
    p = _sweep(tmp_path, "A1")                                     # L = 2 best at the top edge (2^-4)
    cfgs = mc.phase_configs(phase, _args(from_results=p))
    assert cfgs and all(isinstance(c["L"], int) and isinstance(c["N"], int) for c in cfgs)
    _write(tmp_path, phase, cfgs)                                  # json.dumps used to raise on np.int64
    if phase == "A1x":
        assert any(c["L"] == 2 and round(math.log2(c["eta"])) == -3 for c in cfgs)


# ---------------------------------------------------------------- finding 3: tau stays on the grid
def test_neighbour_taus_are_grid_values(tmp_path):
    rows = []
    for t in mc.TAU_GRID + (None,):
        for e in range(-11, -3):
            v = 3.5 + 0.03 * (e + 4) ** 2 + (0.2 * math.log10(t / 0.0562341) ** 2 if t else 0.1)
            rows.append(dict(phase="AT0", scheme="mup", N=256, L=2, eta=2.0 ** e, tau_ema=t, seed=0, val_loss=v,
                             diverged=False, kind="train", notes="shared_base"))
    p = tmp_path / "AT0.parquet"
    pd.DataFrame(rows).to_parquet(p)
    ext = mc.phase_configs("AT0x", _args(from_results=str(p)))       # best (0.0562, 2^-4): new eta column only
    assert {c["tau_ema"] for c in ext} == {0.0316228, 0.0562341, 0.1}
    assert all(t in mc.TAU_GRID for t in {c["tau_ema"] for c in ext})
    assert mc.snap_tau(0.562341 * 10 ** 0.25) == 1.0 and mc.snap_tau(0.123) == 0.123
    at1 = mc.phase_configs("AT1", _args(tau=0.1, eta_center=2.0 ** -8))
    assert sorted({c["tau_ema"] for c in at1}) == [0.0316228, 0.0562341, 0.1, 0.177828, 0.316228]


# ---------------------------------------------------------------- finding 4: noise-scale edge cases
def test_noise_estimates_nan_when_not_positive():
    assert math.isnan(tr.noise_estimates(1.0, 2.0, 4, 32)[2])        # s_b < s_B: tr Sigma < 0
    assert math.isnan(tr.noise_estimates(10.0, 0.1, 4, 32)[2])       # |G|^2 < 0
    assert tr.noise_estimates(2.0, 1.0, 4, 32)[2] > 0
    rows = [dict(step=0, noise_sb=2.0, noise_sB=1.0, noise_n=1), dict(step=5, noise_sb=float("inf"),
                                                                      noise_sB=float("nan"), noise_n=1)]
    out = tr.noise_summary(rows, 10, 32, 4, diverged=True)
    assert all(math.isnan(v) for k, v in out.items() if k != "noise_b")


# ---------------------------------------------------------------- finding 5: A3 / A2 see A1x
def test_followups_read_the_edge_extension(tmp_path, capsys):
    p = _sweep(tmp_path, "A1", base_best=-8)
    ext = pd.read_parquet(p).iloc[:1].assign(eta=2.0 ** -12, val_loss=9.0, notes="est_a100_h=1")
    ext.to_parquet(tmp_path / "A1x.parquet")
    import select_followups as sf
    assert len(sf.read_sweep(p, "A3")) == len(pd.read_parquet(p)) + 1
    assert len(sf.read_sweep(p, "A3x")) == len(pd.read_parquet(p))      # A3x reads A3x, not A1x
    mc.phase_configs("A3", _args(from_results=p))
    assert "A1x.parquet" in capsys.readouterr().out


# ---------------------------------------------------------------- finding 6: AT0 heat map
def test_at0_map_labels_and_star(tmp_path, monkeypatch):
    import plot_tau
    rows = []
    for t in mc.TAU_GRID + (None,):
        for e in range(-11, -3):
            if t == 0.01 and e == -11:
                continue                                            # a cell never run
            v = np.inf if e == -4 and t == 0.562341 else 3.5 + 0.03 * (e + 7) ** 2 + (
                0.2 * math.log10(t / 0.316228) ** 2 if t else 0.1)
            rows.append(dict(run_id=f"r{t}_{e}", phase="AT0", scheme="mup", N=256, L=2, eta=2.0 ** e, tau_ema=t,
                             seed=0, val_loss=v if np.isfinite(v) else np.nan, diverged=not np.isfinite(v),
                             kind="train", notes="shared_base"))
    pd.DataFrame(rows).to_parquet(tmp_path / "AT0.parquet")
    pd.DataFrame([dict(rows[0], run_id="x1", eta=2.0 ** -7, tau_ema=1.0, val_loss=3.0)]).to_parquet(
        tmp_path / "AT0x.parquet")                                   # an extension point that wins
    got = {}
    monkeypatch.setattr(plot_tau, "_save", lambda fig, out: got.update(fig=fig))
    plot_tau.plot_at0([str(tmp_path / "AT0.parquet")], str(tmp_path / "x.png"))
    ax = got["fig"].axes[0]
    labels = [t.get_text() for t in ax.texts]
    assert labels.count("–") >= 1 and labels.count("div") == 1
    assert "τ* = 1" in ax.get_title()                                # the star uses the same rows (incl. AT0x)
