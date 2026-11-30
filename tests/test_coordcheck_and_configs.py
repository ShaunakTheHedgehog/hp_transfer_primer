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


def _make(phase, tmp_path, from_results=None, **kw):
    import make_configs as mc
    if phase in ("A1", "AT1") and from_results is None and not kw:
        kw = dict(tau=0.1, eta_center=2.0 ** -8)          # default for tests that only need a valid A1
    args = types.SimpleNamespace(from_results=from_results, tau=kw.get("tau"), eta_center=kw.get("eta_center"))
    return mc.phase_configs(phase, args)


def test_phase_counts_and_validity(tmp_path):
    exp = {"A0": 72, "F2A0": 72, "A1": 128, "AT0": 72, "AT1": 30, "B1": 112, "F2eta": 8 + 3 * 6 * 8, "F2sigma": 9 + 3 * 6 * 9,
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
    assert {c["gpu_class"] for c in a1 if c["L"] <= 16} == {"mig"}
    assert {c["gpu_class"] for c in a1 if c["L"] in (32, 64)} == {"full"}
    assert sorted({round(math.log2(c["eta"])) for c in a1}) == list(range(-11, -3))     # fixed 2^-11 .. 2^-4
    assert all(c["scheme"] == "mup" and "shared_base" in c["notes"] for c in a1 if c["L"] == 2)
    assert all(c["grad_clip"] == 1.0 for c in a1)                          # Fig. 3: clip for every scheme


def test_ladder_a_recipe(tmp_path):
    """Recipe Sec. 7a: hardware table, micro-batch divides Eq. 46's B, time limits, tau explicit everywhere,
    AT0 / AT1 grids, A0 at tau = 0.1 with the full run's step count."""
    import make_configs as mc
    from hptp.flops import run_size
    from hptp.param_tables import lambda_from_tau
    at0 = _make("AT0", tmp_path)
    taus = sorted({c["tau_ema"] for c in at0 if c["tau_ema"]})
    assert np.allclose(taus, [0.01 * 10 ** (k / 4) for k in range(8)], rtol=1e-5)
    assert sum(c["tau_ema"] is None for c in at0) == 8                     # no-decay control column
    assert sorted({round(math.log2(c["eta"])) for c in at0}) == list(range(-11, -3))
    assert all(c["L"] == 2 and "shared_base" in c["notes"] for c in at0)
    exp_tl = {L: min(24.0, 3 * run_size(256, L)["tokens"] / mc.A_HW[L][3] / 3600 + 1) for L in mc.A_HW}
    for c in at0 + _make("A1", tmp_path) + _make("AT1", tmp_path):
        r = RunConfig.from_dict(c)
        assert "tau_ema" in c and r.grad_clip == 1.0 and r.seed == 0 and r.tokens is None
        cls, micro, ckpt, _ = mc.A_HW[r.L]
        assert (c["gpu_class"], r.micro_batch, r.grad_ckpt) == (cls, micro, ckpt)
        assert run_size(256, r.L)["batch_size"] % r.micro_batch == 0
        tl = float(c["notes"].split("tlim_h=")[1].split(";")[0])
        assert abs(tl - exp_tl[r.L]) < 0.01
    assert {c["L"]: c["gpu_class"] for c in _make("A1", tmp_path)}[32] == "full"
    at1 = _make("AT1", tmp_path)
    assert {c["L"] for c in at1} == {16, 32} and {c["eta"] for c in at1} == {2.0 ** -8}
    assert np.allclose(sorted({c["tau_ema"] for c in at1}), [0.1 * 10 ** (k / 4) for k in range(-2, 3)], rtol=1e-5)
    for c in _make("A0", tmp_path):
        s = run_size(256, c["L"])
        assert c["lam"] == pytest.approx(lambda_from_tau(0.1, 2.0 ** -8, s["steps"]))
    with pytest.raises(ValueError):                                       # tau must never be left implicit
        mc.train_cfg("A1", "mup", 256, 4, 2.0 ** -8, 0, **mc.A_KW)
    assert {c["tau_ema"] for c in _make("A1", tmp_path, tau=0.2)} == {0.2}   # A1 needs only tau
    with pytest.raises(SystemExit):
        _make("AT1", tmp_path, tau=0.1)                                    # AT1 needs --eta-center too


def _fake_at0(tmp_path, best_tau, best_e, nowd_gap=0.08, name="AT0.parquet"):
    import make_configs as mc
    rows = []
    for tau in mc.TAU_GRID + (None,):
        for e in range(-11, -3):
            v = 3.5 + 0.03 * (e - best_e) ** 2 + (0.2 * math.log10(tau / best_tau) ** 2 if tau else nowd_gap)
            rows.append(dict(phase="AT0", scheme="mup", N=256, L=2, eta=2.0 ** e, tau_ema=tau, seed=0, val_loss=v,
                             diverged=False, kind="train", notes="est_a100_h=1;shared_base"))
    p = tmp_path / name
    pd.DataFrame(rows).to_parquet(p)
    return p


def test_tau_selection_rules(tmp_path):
    import make_configs as mc
    p = _fake_at0(tmp_path, 0.316228, -7)
    tau, eta = mc.select_tau_eta(str(p), verbose=False)
    assert tau == pytest.approx(0.316228) and eta == 2.0 ** -7               # clear winner, not pulled to 0.1
    with pytest.raises(SystemExit, match="pinned"):                         # A1 must agree with the pinned AT0
        _make("A1", tmp_path, str(p))                                        # result (tau* 0.178; tests/test_tau_pinned)
    # a tie within 0.01 nats goes to the tau closest to 0.1
    flat = pd.read_parquet(p).assign(val_loss=lambda d: np.where(d.tau_ema.isna(), 9.0, 3.5 +
                                     0.03 * (np.log2(d.eta) + 7) ** 2 + 0.001 * np.log10(d.tau_ema.fillna(1))))
    (tmp_path / "flat").mkdir()
    flat.to_parquet(tmp_path / "flat" / "AT0.parquet")
    assert mc.select_tau_eta(str(tmp_path / "flat" / "AT0.parquet"), verbose=False)[0] == pytest.approx(0.1)
    # no weight decay winning clearly stops the plan
    q = _fake_at0(tmp_path, 0.1, -8, nowd_gap=-0.05, name="AT0_nowd.parquet")
    with pytest.raises(SystemExit):
        mc.select_tau_eta(str(q), verbose=False)


def test_at0x_completes_the_neighbourhood(tmp_path):
    import make_configs as mc
    p = _fake_at0(tmp_path, 0.01, -4)                                        # corner of both grids
    ext = _make("AT0x", tmp_path, str(p))
    pts = {(round(c["tau_ema"], 4), round(math.log2(c["eta"]))) for c in ext}
    assert pts == {(0.0056, -5), (0.0056, -4), (0.0056, -3), (0.01, -3), (0.0178, -3)}
    assert all("shared_base" in c["notes"] and c["L"] == 2 for c in ext)
    assert _make("AT0x", tmp_path, str(_fake_at0(tmp_path, 0.1, -8, name="AT0b.parquet"))) == []   # interior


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
        assert c["gpu_class"] == "gpu40" and c["steps"] == 10


def _fake_sweep(phase, sizes, schemes, opt_of):
    rows = []
    for (N, L) in sizes:
        base = (N, L) == sizes[0]
        for s in (("mup",) if base else schemes):
            for e in range(-11, -4):
                v = 3.0 + 0.05 * (e - opt_of(s, L)) ** 2 - 0.1 * math.log2(L)
                rows.append(dict(phase=phase, scheme=s, N=N, L=L, eta=2.0 ** e, seed=0, val_loss=v, diverged=False,
                                 kind="train", tau_ema=0.1 if phase.startswith("A") else np.nan,
                                 notes="est_a100_h=1" + (";shared_base" if base else "")))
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
    for c in a2 + a3 + a1x:                                     # follow-ups inherit the sweep's tau explicitly
        assert c["tau_ema"] == 0.1 and "_tau0.1" in c["run_id"]
    a3cfg = {c["scheme"]: c for c in a3}["completep"]
    assert (a3cfg["gpu_class"], a3cfg["micro_batch"], a3cfg["grad_ckpt"]) == ("full", 8, False)
    # A3x: the missing neighbour(s) of each scheme's best A3 point
    rows = []
    for c in a3:
        e = round(math.log2(c["eta"]))
        best = {"completep": -8, "mup": min(by["mup"])}.get(c["scheme"], sorted(by[c["scheme"]])[1])
        rows.append(dict(c, val_loss=3.0 + 0.05 * (e - best) ** 2, diverged=False))
    q = tmp_path / "A3.parquet"
    pd.DataFrame(rows).to_parquet(q)
    a3x = {(c["scheme"], round(math.log2(c["eta"]))) for c in _make("A3x", tmp_path, str(q))}
    assert ("mup", min(by["mup"]) - 1) in a3x and not any(s == "completep" for s, _ in a3x)
    mixed = df.assign(tau_ema=np.where(df.L == 4, 0.2, 0.1))
    mixed.to_parquet(tmp_path / "mixed.parquet")
    with pytest.raises(SystemExit):                             # a sweep with mixed tau cannot seed follow-ups
        _make("A3", tmp_path, str(tmp_path / "mixed.parquet"))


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
