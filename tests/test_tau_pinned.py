"""A1 / AT1 use the pinned AT0 result (tau* = 0.178, eta*_base = 2^-7; recipe run log 2026-11-30)."""
import math
import os
import sys
import types

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "suites", "s3_completep")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts")))
import make_configs as mc  # noqa: E402
import preflight_ladderA as pf  # noqa: E402

AT0 = os.path.join(os.path.dirname(__file__), "..", "results", "della_collected", "AT0.parquet")


def _args(**kw):
    return types.SimpleNamespace(from_results=kw.get("from_results"), tau=kw.get("tau"), eta_center=kw.get("eta_center"))


def test_pinned_values():
    assert mc.A_TAU_STAR in mc.TAU_GRID and math.isclose(mc.A_TAU_STAR, 0.01 * 10 ** 1.25, rel_tol=1e-5)
    assert mc.A_ETA_STAR_BASE == 2.0 ** -7


def test_a1_and_at1_default_to_the_pinned_result():
    a1 = mc.phase_configs("A1", _args())
    assert len(a1) == 128 and {c["tau_ema"] for c in a1} == {0.177828}
    assert sorted({round(math.log2(c["eta"])) for c in a1}) == list(range(-11, -3))
    at1 = mc.phase_configs("AT1", _args())
    assert len(at1) == 30 and {c["eta"] for c in at1} == {2.0 ** -7}
    assert sorted({c["tau_ema"] for c in at1}) == [0.0562341, 0.1, 0.177828, 0.316228, 0.562341]
    assert sorted({c["L"] for c in at1}) == [16, 32]


@pytest.mark.skipif(not os.path.exists(AT0), reason="collected AT0 results not present")
def test_real_at0_reproduces_the_pinned_result():
    assert mc.phase_configs("A1", _args(from_results=AT0)) == mc.phase_configs("A1", _args())


def test_disagreeing_at0_stops(tmp_path):
    rows = [dict(phase="AT0", scheme="mup", N=256, L=2, eta=2.0 ** e, tau_ema=t, seed=0, diverged=False,
                 kind="train", notes="shared_base", val_loss=3.5 + 0.03 * (e + 8) ** 2 + 0.2 * math.log10(t / 0.1) ** 2)
            for t in mc.TAU_GRID for e in range(-11, -3)]
    p = tmp_path / "AT0.parquet"
    pd.DataFrame(rows).to_parquet(p)                    # selects tau = 0.1, eta = 2^-8
    with pytest.raises(SystemExit, match="pinned"):
        mc.phase_configs("A1", _args(from_results=str(p)))
    assert {c["tau_ema"] for c in mc.phase_configs("A1", _args(tau=0.1))} == {0.1}     # manual override still works


def test_preflight_checks_at1_eta(tmp_path):
    d = str(tmp_path / "cfg")
    mc.write("A1", mc.phase_configs("A1", _args()), d)
    mc.write("AT1", mc.phase_configs("AT1", _args()), d)
    pf.main([d, "A1", "AT1", "--tau", "0.177828", "--eta-center", str(2.0 ** -7)])
    with pytest.raises(SystemExit):
        pf.main([d, "AT1", "--tau", "0.177828", "--eta-center", str(2.0 ** -8)])
    with pytest.raises(SystemExit):
        pf.main([d, "A1", "--tau", "0.1"])


def test_every_ladder_a_train_config_needs_tau():
    """Audit 2026-12-01, finding 4: the guard covers all of Ladder A except the named pre-tuning infrastructure tests."""
    with pytest.raises(ValueError, match="tau_ema"):
        mc.train_cfg("Anew", "completep", mc.A_N, 8, 2.0 ** -7, 0, **mc.A_KW)
    assert "tau_ema" not in mc.train_cfg("requeue2", "completep", mc.A_N, 16, 2.0 ** -8, 0, **mc.A_KW)


def test_at0_symmetric_tie_goes_to_the_lower_loss(tmp_path):
    """Audit 2026-12-01, finding 5: 0.0562 and 0.178 sit a quarter decade either side of 0.1; with 0.1 itself out of
    the tie, the lower loss decides (not 6-digit rounding)."""
    for lower in (0.0562341, 0.177828):
        rows = []
        for t in mc.TAU_GRID + (None,):
            for e in range(-11, -3):
                v = 4.0 + 0.01 * (e + 7) ** 2
                if t is None or abs(t - 0.1) < 1e-9:
                    v += 0.05
                elif math.isclose(t, lower, rel_tol=1e-5):
                    v -= 0.002
                elif not (math.isclose(t, 0.0562341, rel_tol=1e-5) or math.isclose(t, 0.177828, rel_tol=1e-5)):
                    v += 0.05
                rows.append(dict(phase="AT0", scheme="mup", N=256, L=2, eta=2.0 ** e, seed=0, val_loss=v,
                                 diverged=False, kind="train", tau_ema=t if t is not None else 0.0,
                                 notes="shared_base"))
        p = tmp_path / f"AT0_{lower}.parquet"
        pd.DataFrame(rows).to_parquet(p)
        tau, eta = mc.select_tau_eta(str(p), verbose=False)
        assert math.isclose(tau, lower, rel_tol=1e-5) and eta == 2.0 ** -7


def test_tau_override_warns_when_from_is_skipped(capsys):
    mc._tau_eta(_args(tau=0.1, from_results="whatever.parquet"), "A1", need_eta=False)
    assert "not re-checked" in capsys.readouterr().err
