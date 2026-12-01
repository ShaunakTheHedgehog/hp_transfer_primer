"""A3 eta bracket (select_followups.a3_etas; decided 2026-12-01 after the Ladder A code audit, finding 1)."""
import math
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "suites", "s3_completep")))
import make_configs as mc  # noqa: E402
import select_followups as sf  # noqa: E402

A1 = os.path.join(os.path.dirname(__file__), "..", "results", "della_collected", "A1.parquet")


@pytest.mark.parametrize("pred", [-7.5, -7.499999999999999, -7.500000000000001])
def test_half_integer_takes_the_four_nearest_points(pred):
    # the float value np.polyfit returns on the real A1 CompleteP points must not decide the bracket
    assert sf.a3_etas(pred, None, -7.0) == [-9.0, -8.0, -7.0, -6.0]


@pytest.mark.parametrize("pred, want", [(-7.0, [-8.0, -7.0, -6.0]), (-7.4, [-8.0, -7.0, -6.0]),
                                        (-7.6, [-9.0, -8.0, -7.0]), (-6.5, [-8.0, -7.0, -6.0, -5.0]),
                                        (-5.0, [-7.0, -6.0, -5.0, -4.0])])
def test_rounding_and_base(pred, want):
    assert sf.a3_etas(pred, None, -7.0) == want                  # base -7 always included


def test_vertex_widens_toward_the_likely_optimum():
    assert sf.a3_etas(-7.0, -7.65, -7.0) == [-9.0, -8.0, -7.0, -6.0]   # SP/muP on the A1 data
    assert sf.a3_etas(-7.0, -7.3, -7.0) == [-8.0, -7.0, -6.0]          # nearest grid point -7: nothing to add


def test_vertex_recovers_an_exact_parabola():
    x = np.arange(-11.0, -3.0)
    for c in (-7.3, -6.8, -8.49):
        y = 3.0 + 0.04 * (x - c) ** 2
        i = int(np.argmin(y))
        assert math.isclose(sf.vertex(x, y, i), c, abs_tol=1e-9)


def test_vertex_falls_back_to_the_grid_point():
    x = np.arange(-11.0, -3.0)
    y = 3.0 + 0.04 * (x + 11.2) ** 2
    assert sf.vertex(x, y, 0) == -11.0                            # edge: no left neighbour
    y2 = y.copy()
    y2[2] = np.inf                                                # diverged neighbour
    assert sf.vertex(x, y2, 1) == -10.0
    flat = np.full_like(x, 3.0)
    assert sf.vertex(x, flat, 3) == -8.0                          # not convex


@pytest.mark.skipif(not os.path.exists(A1), reason="collected A1 results not present")
def test_a3_on_the_real_a1_results():
    args = types.SimpleNamespace(from_results=A1, tau=None, eta_center=None)
    by = {}
    for c in mc.phase_configs("A3", args):
        assert c["L"] == 128 and c["seed"] == 0 and c["tau_ema"] == 0.177828
        by.setdefault(c["scheme"], []).append(round(math.log2(c["eta"])))
    assert {s: sorted(v) for s, v in by.items()} == {"mup": [-9, -8, -7, -6], "completep": [-9, -8, -7, -6],
                                                     "alpha05": [-7, -6, -5, -4]}


@pytest.mark.skipif(not os.path.exists(A1), reason="collected A1 results not present")
@pytest.mark.parametrize("bad", [None, 2.0 ** -7.5, 2.0 ** -11, "drop_minus9"])
def test_preflight_recomputes_a3_etas(tmp_path, bad):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts")))
    import preflight_ladderA as pf
    cfgs = mc.phase_configs("A3", types.SimpleNamespace(from_results=A1, tau=None, eta_center=None))
    if bad == "drop_minus9":                       # the old 10-run bracket for CompleteP
        cfgs = [c for c in cfgs if not (c["scheme"] == "completep" and round(math.log2(c["eta"])) == -9)]
    elif bad is not None:                          # move one CompleteP run off the lattice / to a wrong octave
        i = next(k for k, c in enumerate(cfgs) if c["scheme"] == "completep" and round(math.log2(c["eta"])) == -6)
        cfgs[i] = dict(cfgs[i], eta=bad, run_id=cfgs[i]["run_id"] + "_x")
    d = str(tmp_path / "cfg")
    mc.write("A3", cfgs, d)
    argv = [d, "A3", "--tau", "0.177828", "--eta-center", str(2.0 ** -7), "--a1", A1]
    if bad is None:
        pf.main(argv)
    else:
        with pytest.raises(SystemExit):
            pf.main(argv)
