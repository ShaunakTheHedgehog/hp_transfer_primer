"""Gradient noise scale logging (McCandlish et al. 2018, App. A.1): estimator, and what the training loop records."""
import math

import numpy as np
import pandas as pd
import pytest
import torch

from hptp import train as tr
from hptp.data import TokenData
from hptp.models.prelN_gpt import PreLNGPT


def test_estimator_recovers_known_G_and_Sigma():
    """Per-sample gradients g_i = G + noise with known |G|^2 and tr(Sigma): batch means of b and B samples,
    averaged over many steps, give back both (and B_simple = tr Sigma / |G|^2)."""
    rng = np.random.default_rng(0)
    d, b, B, n = 50, 4, 32, 4000
    G = rng.normal(size=d)
    sd = rng.uniform(0.5, 3.0, size=d)                      # diagonal Sigma
    s_b, s_B = [], []
    for _ in range(n):
        g = G + rng.normal(size=(B, d)) * sd
        s_b.append(np.sum(g[:b].mean(0) ** 2))
        s_B.append(np.sum(g.mean(0) ** 2))
    G2, trS, bs = tr.noise_estimates(np.mean(s_b), np.mean(s_B), b, B)
    assert G2 == pytest.approx(np.sum(G ** 2), rel=0.05)
    assert trS == pytest.approx(np.sum(sd ** 2), rel=0.05)
    assert bs == pytest.approx(np.sum(sd ** 2) / np.sum(G ** 2), rel=0.1)
    # the test can fail: mixing up the small- and full-batch norms (a plausible bug) gives a negative tr(Sigma)
    assert tr.noise_estimates(np.mean(s_B), np.mean(s_b), b, B)[1] < 0


def _cfg(tmp_path, tiny_data, tag, **kw):
    d = dict(run_id=f"t_{tag}", phase="test", scheme="completep", N=32, L=4, eta=2 ** -6, d_head=16, n_base=32,
             l_base=2, vocab_size=256, seq_len=16, tokens=16 * 8 * 30, batch_size=8, micro_batch=2,
             eval_points=3, eval_tokens_periodic=200, eval_tokens_final=1000, log_every=1, compile=False,
             coord_log=False, data_dir=tiny_data, runs_dir=str(tmp_path / f"runs_{tag}"),
             results_dir=str(tmp_path / f"res_{tag}"))
    d.update(kw)
    return tr.RunConfig.from_dict(d)


def test_loop_records_first_microbatch_and_full_batch(tmp_path, tiny_data):
    """Row 0: noise_sb = |grad of the mean loss over the first micro-batch|^2 at the initial weights (recomputed
    here independently), noise_sB = pre-clip grad_norm^2. Clipping does not change either."""
    cfg = _cfg(tmp_path, tiny_data, "nz", grad_clip=1e-3)
    r = tr.train(cfg, device=torch.device("cpu"), dtype_override=torch.float64)
    c = pd.read_parquet(tmp_path / "runs_nz" / "test" / "t_nz" / "curves.parquet")
    assert (c.noise_n == 1).all()
    assert np.allclose(c.noise_sB, c.grad_norm ** 2, rtol=1e-6)      # grad_norm column is fp32
    # independent recomputation of step 0's first micro-batch gradient
    data = TokenData(tiny_data, 16)
    order = data.order(0, 30 * 8)
    seqs = torch.from_numpy(data.get_seqs(order[:2]))
    m = PreLNGPT(cfg.model_config("sdpa"), seed=0).double()
    _, loss = m(seqs[:, :-1], seqs[:, 1:])
    loss.backward()
    sb0 = sum(float(p.grad.pow(2).sum()) for p in m.parameters() if p.grad is not None)
    assert c.noise_sb.iloc[0] == pytest.approx(sb0, rel=1e-6)          # norm summed in fp32
    assert r["noise_b"] == 2 and math.isfinite(r["noise_trS_late"])
    assert all(f"noise_Bsimple_f{k}" in r for k in range(10, 101, 10))


def test_window_means_and_no_accumulation(tmp_path, tiny_data):
    """log_every = 5: each row holds the mean over the steps since the previous row; accum = 1 records nothing."""
    r = tr.train(_cfg(tmp_path, tiny_data, "w5", log_every=5), device=torch.device("cpu"))
    c = pd.read_parquet(tmp_path / "runs_w5" / "test" / "t_w5" / "curves.parquet")
    assert c.noise_n.sum() == 30 and c.noise_n.iloc[0] == 1          # row at step 0, then windows of 5
    r1 = tr.train(_cfg(tmp_path, tiny_data, "a1", micro_batch=8), device=torch.device("cpu"))
    c1 = pd.read_parquet(tmp_path / "runs_a1" / "test" / "t_a1" / "curves.parquet")
    assert "noise_sb" not in c1 and math.isnan(r1["noise_Bsimple_late"]) and math.isnan(r1["noise_b"])


def test_noise_logging_does_not_change_training(tmp_path, tiny_data):
    on = tr.train(_cfg(tmp_path, tiny_data, "on"), device=torch.device("cpu"), dtype_override=torch.float64)
    off = tr.train(_cfg(tmp_path, tiny_data, "off", noise_log=False), device=torch.device("cpu"),
                   dtype_override=torch.float64)
    assert on["val_loss"] == off["val_loss"]


def test_noise_window_survives_requeue(tmp_path, tiny_data, monkeypatch):
    """A requeue in the middle of a logging window (after step 3 of the window 1..7) loses nothing."""
    dev = torch.device("cpu")
    full = tr.train(_cfg(tmp_path, tiny_data, "rf", log_every=7), device=dev, dtype_override=torch.float64)
    cfg = _cfg(tmp_path, tiny_data, "rr", log_every=7)
    orig = tr.lr_factor

    def lr_and_stop(t, steps, warm):
        if t == 3:
            tr._Stop.flag = True
        return orig(t, steps, warm)
    monkeypatch.setattr(tr, "lr_factor", lr_and_stop)
    with pytest.raises(SystemExit):
        tr.train(cfg, device=dev, dtype_override=torch.float64)
    tr._Stop.flag = False
    monkeypatch.setattr(tr, "lr_factor", orig)
    res = tr.train(cfg, device=dev, dtype_override=torch.float64)
    c1 = pd.read_parquet(tmp_path / "runs_rf" / "test" / "t_rf" / "curves.parquet")
    c2 = pd.read_parquet(tmp_path / "runs_rr" / "test" / "t_rr" / "curves.parquet")
    assert list(c1.noise_n) == list(c2.noise_n)
    assert np.allclose(c1.noise_sb, c2.noise_sb, rtol=1e-10)
    assert res["noise_Bsimple_late"] == pytest.approx(full["noise_Bsimple_late"], rel=1e-10)


def test_bcrit_is_the_progress_weighted_mean():
    """noise_bcrit = E_min / S_min with each tenth's S_min share = 1 / (1 + B_simple / B) (equal steps per tenth)."""
    B = 32.0
    assert tr.noise_bcrit([20.0] * 10, B) == (pytest.approx(20.0), 0)     # constant noise scale -> itself
    v = np.array([4.0, 10, 12, 15, 20, 25, 30, 40, 60, 120])
    # brute force: integrate dS = dS_min (1 + v/B) over equal step slices -> dS_min = dS / (1 + v/B)
    dS_min = 1.0 / (1.0 + v / B)
    want = np.sum(v * dS_min) / np.sum(dS_min)
    got, dropped = tr.noise_bcrit(v, B)
    assert got == pytest.approx(want) and dropped == 0
    assert abs(got - v.mean()) > 1.0                                       # differs from a plain average
    w = v.copy(); w[8] = np.nan; w[3] = -1.0                               # failed tenths are dropped and counted
    got2, dropped2 = tr.noise_bcrit(w, B)
    keep = np.array([0, 1, 2, 4, 5, 6, 7, 9])
    assert dropped2 == 2 and got2 == pytest.approx(np.sum(v[keep] * dS_min[keep]) / np.sum(dS_min[keep]))
    assert math.isnan(tr.noise_bcrit([np.nan] * 10, B)[0])


def test_bcrit_reproduces_the_run_log_batch_check():
    import os
    p = os.path.join(os.path.dirname(__file__), "..", "results", "della_collected", "A1.parquet")
    if not os.path.exists(p):
        pytest.skip("collected A1 results not present")
    d = pd.read_parquet(p)
    cols = [f"noise_Bsimple_f{10 * k}" for k in range(1, 11)]
    got = []
    for L in (2, 4, 8, 16, 32, 64):
        c = d[(d.L == L) & np.isclose(d.eta, 2.0 ** -7) & ((d.scheme == "completep") | (L == 2))].iloc[0]
        got.append(round(tr.noise_bcrit(c[cols].values.astype(float), c.micro * c.accum)[0]))
    assert got == [15, 21, 28, 43, 54, 69]                                 # recipe Sec. 12, A1 row
