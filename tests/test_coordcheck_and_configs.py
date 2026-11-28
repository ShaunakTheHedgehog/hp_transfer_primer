"""Coordinate check runs and shows the expected depth trend; config generation and follow-up selection."""
import json
import math
import types

import numpy as np
import pandas as pd
import pytest

from hptp.coordcheck import CoordConfig, coord_run
from hptp.train import RunConfig


def _coord(tiny_data, scheme, L, full=False):
    c = CoordConfig(run_id="c", phase="t", scheme=scheme, N=32, L=L, eta=2 ** -6, d_head=16, n_base=32, l_base=2,
                    vocab_size=256, seq_len=16, sigma=0.06, batch=8, micro=4, steps=4, dtype="fp32",
                    data_dir=tiny_data)
    df, blocks = coord_run(c, device=__import__("torch").device("cpu"))
    return (df, blocks) if full else df


def test_coordcheck_depth_trend(tiny_data):
    """After a few steps, µP's residual stream change grows with depth much faster than CompleteP's."""
    r = {}
    for s in ("mup", "completep"):
        for L in (2, 32):
            df = _coord(tiny_data, s, L)
            assert list(df.step) == list(range(5)) and np.isnan(df.fro_h_vs_1.iloc[0])
            r[(s, L)] = df.rms_dh.iloc[-1]
    assert r[("mup", 2)] == pytest.approx(r[("completep", 2)])          # identical at the base depth
    assert r[("mup", 32)] / r[("mup", 2)] > 3 * (r[("completep", 32)] / r[("completep", 2)])


def test_block_probe_rows(tiny_data):
    """Per-block rows: Desideratum 2 share and Eq. 4 laziness, finite, one row per block."""
    for s, L in (("completep", 8), ("alpha05", 8)):
        _, b = _coord(tiny_data, s, L, full=True)
        assert list(b.block) == list(range(L))
        assert np.isfinite(b.d2_rms).all() and (b.d2_rms > 0).all()
        assert np.isfinite(b.lazy).all() and (b.lazy >= 0).all()


def test_block_probe_linearization_is_exact_for_tiny_steps(tiny_data):
    """The nonlinear part of a sign-like Adam step is O(eta^2) and the linear part O(eta), so the Eq. 4 ratio
    must be small for a tiny LR and shrink ~10x when eta shrinks 10x (checks the JVP)."""
    import torch
    lazy = {}
    for eta in (1e-5, 1e-6):
        c = CoordConfig(run_id="c", phase="t", scheme="completep", N=32, L=4, eta=eta, d_head=16, n_base=32,
                        l_base=2, vocab_size=256, seq_len=16, batch=4, micro=4, steps=1, dtype="fp32",
                        data_dir=tiny_data)
        _, b = coord_run(c, device=torch.device("cpu"), param_dtype=torch.float64)
        lazy[eta] = b.lazy.values
    assert (lazy[1e-6] < 1e-3).all()
    assert np.allclose(lazy[1e-5] / lazy[1e-6], 10, rtol=0.2)


def mc_hw():
    import make_configs as mc
    return mc.F2_HW


def _make(phase, tmp_path, from_results=None):
    import make_configs as mc
    args = types.SimpleNamespace(from_results=from_results)
    return mc.phase_configs(phase, args)


def test_phase_counts_and_validity(tmp_path):
    exp = {"A0": 72, "F2A0": 72, "A1": 112, "B1": 112, "F2eta": 8 + 3 * 6 * 8, "F2sigma": 9 + 3 * 6 * 9,
           "smoke": 54, "smoke_coord": 42, "smoke_f2": 6 + 3 * 3 * 6, "smoke_cdepth": 7 * 3 * 2 * 2,
           "smoke_cwidth": 5 * 3 * 2 * 2, "clip": 16, "pilot": 4, "mbprobe": 11, "mbprobe2": 3, "requeue": 1, "requeue2": 1}
    for ph, n in exp.items():
        cfgs = _make(ph, tmp_path)
        assert len(cfgs) == n, ph
        assert len({c["run_id"] for c in cfgs}) == n, ph
        for c in cfgs:
            if c["kind"] == "coord":
                CoordConfig.from_dict(c)
            else:
                RunConfig.from_dict(c)
    a1 = _make("A1", tmp_path)
    assert {c["gpu_class"] for c in a1 if c["L"] <= 8} == {"mig"}
    assert {c["gpu_class"] for c in a1 if c["L"] in (16, 32, 64)} == {"gpu40"}
    assert sorted({round(math.log2(c["eta"])) for c in a1}) == list(range(-11, -4))
    assert all(c["scheme"] == "mup" and "shared_base" in c["notes"] for c in a1 if c["L"] == 2)
    assert all(c["grad_clip"] == 1.0 for c in a1)                          # Fig. 3: clip for every scheme


def test_fig2_configs(tmp_path):
    """Fig. 2 ladder: Table 4 settings (300M tokens, B = 128, lambda = 0), no clipping, eta and sigma grids."""
    from hptp.flops import run_size
    for ph in ("F2eta", "F2sigma"):
        cfgs = _make(ph, tmp_path)
        for c in cfgs:
            r = RunConfig.from_dict(c)
            assert r.tokens == 1144 * 128 * 2048 and r.batch_size == 128 and r.tau_ema is None
            assert r.grad_clip is None and r.ladder == "F2"
            assert run_size(r.N, r.L, tokens=r.tokens, batch_size=r.batch_size)["steps"] == 1144
        assert {c["L"] for c in cfgs} == {2, 4, 8, 16, 32, 64, 128}
    eta = _make("F2eta", tmp_path)
    assert sorted({round(math.log2(c["eta"])) for c in eta}) == list(range(-11, -3))
    assert all(c["sigma"] == 0.02 for c in eta) if "sigma" in eta[0] else True
    sig = _make("F2sigma", tmp_path)
    assert sorted({round(math.log2(c["sigma"])) for c in sig}) == list(range(-10, -1))
    assert {c["eta"] for c in sig} == {2.0 ** -8} and all("sigma_row" in c["notes"] for c in sig)
    g = {c["L"]: c["gpu_class"] for c in eta}
    assert g[32] == "mig" and g[64] == "full" and g[128] == "full"       # whole A100s, never 3g.40gb slices
    for c in eta + sig:                                                  # hardware table F2_HW, measured limits
        cls, micro, ckpt, tps = mc_hw()[c["L"]]
        assert (c["gpu_class"], c["micro_batch"], c["grad_ckpt"]) == (cls, micro, ckpt)
        tl = float(c["notes"].split("tlim_h=")[1].split(";")[0])
        assert abs(tl - (3 * c["tokens"] / tps / 3600 + 1.0)) < 0.01 and tl <= 24
    probe = _make("mbprobe2", tmp_path)                                  # probes keep their own class, no tlim
    assert all(c["gpu_class"] == "full" and not c["grad_ckpt"] and "tlim_h" not in c["notes"] for c in probe)
    a0 = {(c["L"], c["scheme"], c["seed"]): c for c in _make("F2A0", tmp_path)}
    assert all(c["batch"] == 128 and c["lam"] == 0.0 and c["grad_clip"] is None and c["sigma"] == 0.02
               and c["ladder"] == "F2" for c in a0.values())
    for c in _make("A0", tmp_path):
        assert c["batch"] == run_size(256, c["L"])["batch_size"] and c["lam"] > 0 and c["grad_clip"] == 1.0


def _fake_sweep(phase, sizes, schemes, opt_of):
    rows = []
    for (N, L) in sizes:
        base = (N, L) == sizes[0]
        for s in (("mup",) if base else schemes):
            for e in range(-11, -4):
                v = 3.0 + 0.05 * (e - opt_of(s, L)) ** 2 - 0.1 * math.log2(L)
                rows.append(dict(phase=phase, scheme=s, N=N, L=L, eta=2.0 ** e, seed=0, val_loss=v, diverged=False,
                                 kind="train", notes="est_a100_h=1" + (";shared_base" if base else "")))
    return pd.DataFrame(rows)


def test_followups(tmp_path):
    sizes = [(256, L) for L in (2, 4, 8, 16, 32, 64)]
    opt_of = lambda s, L: -8 if s == "completep" else -8 - math.log2(L / 2) / 2      # µP optimum drifts down
    df = _fake_sweep("A1", sizes, ("mup", "alpha05", "completep"), opt_of)
    p = tmp_path / "A1.parquet"
    df.to_parquet(p)
    a2 = _make("A2", tmp_path, str(p))
    assert len(a2) == (1 + 3 * 5) * 3 * 2
    a3 = _make("A3", tmp_path, str(p))
    by = {}
    for c in a3:
        assert c["L"] == 128 and c["N"] == 256
        by.setdefault(c["scheme"], set()).add(round(math.log2(c["eta"])))
    assert -8 in by["completep"] and by["completep"] <= {-9, -8, -7}
    assert min(by["mup"]) <= -10                       # bracket follows the extrapolated drift
    a1x = _make("A1x", tmp_path, str(p))
    assert all(round(math.log2(c["eta"])) == -12 for c in a1x)   # µP at L=64 hits the low edge -> add 2^-12


def test_fig2_followups(tmp_path):
    sizes = [(256, L) for L in (2, 4, 8, 16, 32, 64, 128)]
    opt_of = lambda s, L: -8 if s == "completep" else -8 + math.log2(L / 2) / 3      # alpha05-like drift up
    df = _fake_sweep("F2eta", sizes, ("mup", "alpha05", "completep"), opt_of)
    df = pd.concat([df, df.iloc[:3].assign(notes="est_a100_h=1;sigma_row", sigma=0.1)], ignore_index=True)
    p = tmp_path / "F2eta.parquet"
    df.to_parquet(p)
    seeds = _make("F2seeds", tmp_path, str(p))
    assert len(seeds) == (1 + 3 * 6) * 3 * 2
    assert all(c["ladder"] == "F2" and c["batch_size"] == 128 and c["tau_ema"] is None and c["grad_clip"] is None
               and c["seed"] in (1, 2) for c in seeds)


# ---------------------------------------------------------------- regressions from the 2026-11-27 code audit
def test_final_eval_uses_full_validation_split(tmp_path):
    """Audit F1: main runs evaluate the final loss on the whole 20M-token validation split."""
    for ph in ("F2eta", "F2sigma", "A1", "B1"):
        for c in _make(ph, tmp_path):
            assert RunConfig.from_dict(c).eval_tokens_final >= 20_000_000


def test_no_saved_models(tmp_path):
    """No phase saves models (resume checkpoints only, deleted when a run finishes)."""
    for ph in ("F2eta", "F2sigma", "A1", "B1", "smoke", "smoke_f2", "pilot", "requeue", "clip"):
        assert {RunConfig.from_dict(c).snapshots for c in _make(ph, tmp_path)} == {""}, ph
    for ph in ("smoke", "smoke_f2", "pilot", "requeue", "clip"):
        assert {c["snapshots"] for c in _make(ph, tmp_path)} == {""}


def test_coord_config_rejects_unknown_keys():
    with pytest.raises(ValueError):
        CoordConfig.from_dict(dict(run_id="x", phase="p", scheme="mup", N=32, L=2, sigmaa=0.1))


def _base_edge_sweep(phase, base_best):
    sizes = [(256, L) for L in (2, 4, 8)]
    opt_of = lambda s, L: base_best if L == 2 else -8
    return _fake_sweep(phase, sizes, ("mup", "alpha05", "completep"), opt_of)


def test_edge_extension_of_shared_base_is_one_tagged_run(tmp_path):
    """Audit F2: an edge minimum at the shared base adds ONE run (scheme mup, tagged shared_base)."""
    p = tmp_path / "A1.parquet"
    _base_edge_sweep("A1", -5).to_parquet(p)
    base = [d for d in _make("A1x", tmp_path, str(p)) if d["L"] == 2]
    assert len(base) == 1 and base[0]["scheme"] == "mup" and "shared_base" in base[0]["notes"]


def test_seed_followups_see_the_base_extension(tmp_path):
    """Audit F2: if the extension point at the base becomes the best, the seed follow-ups bracket it."""
    a1 = _base_edge_sweep("A1", -4)
    ext = a1[(a1.L == 2)].iloc[:1].assign(eta=2.0 ** -4, val_loss=2.0, notes="est_a100_h=1;shared_base")
    p = tmp_path / "A1all.parquet"
    pd.concat([a1, ext], ignore_index=True).to_parquet(p)
    base_etas = sorted({round(math.log2(d["eta"])) for d in _make("A2", tmp_path, str(p)) if d["L"] == 2})
    assert -4 in base_etas


def test_probe_does_not_touch_global_rng(tiny_data, tiny_cfg):
    """Audit F5: building the coordinate probe leaves the global torch RNG untouched."""
    import torch
    from hptp.coordlog import Probe
    x = torch.arange(32).reshape(2, 16)
    torch.manual_seed(123)
    before = torch.random.get_rng_state().clone()
    Probe(tiny_cfg("completep", 32, 2), 0, x, device=torch.device("cpu"))
    assert torch.equal(before, torch.random.get_rng_state())
