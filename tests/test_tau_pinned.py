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
