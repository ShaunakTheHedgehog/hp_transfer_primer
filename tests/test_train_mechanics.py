"""Sizing (Eq. 46, TPP, warmup, lambda from tau), data order, grad accumulation, checkpoint/resume."""
import math

import numpy as np
import pandas as pd
import pytest
import torch

from hptp import param_tables as pt
from hptp import train as tr
from hptp.data import TokenData
from hptp.flops import batch_size_eq46, lr_factor, paper_flops_per_token, run_size, warmup_steps
from hptp.models.prelN_gpt import PreLNGPT, param_count


# ---------------------------------------------------------------- sizing
@pytest.mark.parametrize("F,B", [(1.25e18, 152), (2.38e19, 408), (3.99e20, 792), (4.10e20, 800), (4.62e20, 816),
                                 (1e16, 32), (1e17, 32)])
def test_eq46_matches_paper_table5(F, B):
    """Rows of Table 5 (Train FLOPS -> B) in Dey et al. 2025."""
    assert batch_size_eq46(F) == B


def test_lambda_from_tau():
    assert pt.lambda_from_tau(0.1407, 2 ** -8, 1000) == pytest.approx(1 / (0.1407 * 2 ** -8 * 1000))
    assert pt.lambda_from_tau(None, 1e-3, 10) == 0.0


def test_schedule():
    steps, warm = 100, 10
    assert lr_factor(0, steps, warm) == pytest.approx(0.1)
    assert lr_factor(9, steps, warm) == pytest.approx(1.0)
    assert lr_factor(10, steps, warm) == pytest.approx(1.0)
    assert lr_factor(99, steps, warm) == pytest.approx(1 / 90)
    assert warmup_steps(1000, 4096) == 100                       # 10% of steps
    assert warmup_steps(10000, 2048 * 1000) == 183               # 375M tokens / (2048*1000) < 10%


def test_param_count_matches_model(tiny_cfg):
    for N, L in [(32, 2), (64, 6)]:
        m = PreLNGPT(tiny_cfg("completep", N, L))
        pc = param_count(N, L, vocab=256)
        assert m.n_params() == pc["total"] and m.n_params(non_embedding=True) == pc["non_emb"]


# Table 5 of Dey et al. 2025: (N, L, steps, B, train FLOPs)
TABLE5 = [(256, 63, 4849, 152, 1.25e18), (1408, 2, 7696, 240, 4.02e18), (448, 125, 8301, 408, 2.38e19),
          (2880, 3, 12169, 472, 4.06e19), (832, 179, 19195, 800, 4.10e20), (4544, 6, 23262, 816, 4.62e20)]


@pytest.mark.parametrize("N,L,steps,B,F", TABLE5)
def test_paper_flop_count_reproduces_table5(N, L, steps, B, F):
    """Our reading of the paper's FLOP convention (notes Sec. 6.2) matches Table 5's FLOPs and batch sizes."""
    D = steps * B * 2048
    assert paper_flops_per_token(N, L) * D == pytest.approx(F, rel=0.01)
    s = run_size(N, L)
    assert s["batch_size"] == B
    assert s["steps"] == pytest.approx(steps, rel=0.01)


def test_ladder_a_sizes():
    """N = 256: P_total (real GPT-2 vocab), 20 TPP, Eq. 46 batch with the paper's FLOP count (notes Sec. 6.2)."""
    exp = {2: (27.3, 32), 4: (28.9, 32), 8: (32.1, 32), 16: (38.4, 48), 32: (51.0, 88), 64: (76.3, 152),
           128: (126.8, 232)}
    for L, (p, b) in exp.items():
        s = run_size(256, L)
        assert s["P_total"] / 1e6 == pytest.approx(p, abs=0.1)
        assert s["batch_size"] == b
        assert s["tpp"] == pytest.approx(20, rel=0.01)


def test_fig2_sizes():
    """Fig. 2: 300M tokens = 1144 steps x 128 x 2048, warmup 10% = 114 steps."""
    s = run_size(256, 128, tokens=1144 * 128 * 2048, batch_size=128)
    assert s["steps"] == 1144 and s["tokens"] == 299_892_736
    assert warmup_steps(1144, 128 * 2048) == 114


# ---------------------------------------------------------------- data
def test_data_order_and_windows(tiny_data):
    d = TokenData(tiny_data, 16)
    o1, o2 = d.order(0, d.n_seq), d.order(0, d.n_seq)
    assert np.array_equal(o1, o2)
    assert len(np.unique(o1)) == d.n_seq                           # no repeats
    assert not np.array_equal(d.order(1, d.n_seq), o1)
    with pytest.raises(ValueError):
        d.order(0, d.n_seq + 1)
    # window i of shard s starts at token (i - cum[s]) * T and has T + 1 tokens
    idx = np.array([0, d.n_seq - 1, int(d.cum[1])])
    seqs = d.get_seqs(idx)
    s0 = np.asarray(d.shards[0][:17], dtype=np.int64)
    assert np.array_equal(seqs[0], s0)
    assert np.array_equal(seqs[2], np.asarray(d.shards[1][:17], dtype=np.int64))
    v = list(d.val_batches(64, 2))
    assert sum(len(a) for a in v) == 4 and v[0].shape[1] == 17


# ---------------------------------------------------------------- grad accumulation
def test_grad_accumulation_equals_full_batch(tiny_cfg):
    m = PreLNGPT(tiny_cfg("completep", 32, 4), seed=0).double()
    x = torch.randint(0, 256, (8, 33), generator=torch.Generator().manual_seed(0))
    _, loss = m(x[:, :-1], x[:, 1:])
    loss.backward()
    g_full = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    for i in range(0, 8, 2):
        _, l = m(x[i:i + 2, :-1], x[i:i + 2, 1:])
        (l / 4).backward()
    for a, p in zip(g_full, m.parameters()):
        assert torch.allclose(a, p.grad, atol=1e-12)


# ---------------------------------------------------------------- end-to-end train + checkpoint/resume
def _cfg(tmp_path, tiny_data, tag, **kw):
    d = dict(run_id=f"t_{tag}", phase="test", scheme="completep", N=32, L=4, eta=2 ** -6, d_head=16, n_base=32,
             l_base=2, vocab_size=256, seq_len=16, tokens=16 * 8 * 30, batch_size=8, micro_batch=4,
             eval_points=3, eval_tokens_periodic=200, eval_tokens_final=1000, log_every=1, compile=False,
             data_dir=tiny_data, runs_dir=str(tmp_path / f"runs_{tag}"), results_dir=str(tmp_path / f"res_{tag}"))
    d.update(kw)
    return tr.RunConfig.from_dict(d)


def test_large_finite_loss_is_not_divergence(tmp_path, tiny_data):
    """Audit 2026-11-28 item 1: a run that starts far above ln V (large sigma) but stays finite must train to its
    last step and report a real validation loss (the old rule stopped anything above 1.5 ln V at step 0)."""
    r = tr.train(_cfg(tmp_path, tiny_data, "bigsig", sigma=4.0, eta=2 ** -8), device=torch.device("cpu"),
                 dtype_override=torch.float64)
    curves = pd.read_parquet(tmp_path / "runs_bigsig" / "test" / "t_bigsig" / "curves.parquet")
    assert curves.train_loss.iloc[0] > 1.5 * math.log(256)            # would have tripped the old rule
    assert r["steps_done"] == 30 and not r["diverged"] and math.isfinite(r["val_loss"])


def test_train_end_to_end_and_resume_is_exact(tmp_path, tiny_data):
    dev = torch.device("cpu")
    full = tr.train(_cfg(tmp_path, tiny_data, "full"), device=dev, dtype_override=torch.float64)
    assert full["steps_done"] == 30 and not full["diverged"] and math.isfinite(full["val_loss"])
    assert full["lambda"] == pytest.approx(pt.lambda_from_tau(0.1407, 2 ** -6, 30))
    # interrupted run: the stop flag makes it checkpoint after its first step and exit with code 99
    cfg = _cfg(tmp_path, tiny_data, "resume")
    tr._Stop.flag = True
    with pytest.raises(SystemExit) as e:
        tr.train(cfg, device=dev, dtype_override=torch.float64)
    assert e.value.code == tr.REQUEUE_EXIT
    tr._Stop.flag = False
    res = tr.train(cfg, device=dev, dtype_override=torch.float64)
    assert res["steps_done"] == 30
    assert res["val_loss"] == pytest.approx(full["val_loss"], abs=1e-12)
    c1 = pd.read_parquet(tmp_path / "runs_full" / "test" / "t_full" / "curves.parquet")
    c2 = pd.read_parquet(tmp_path / "runs_resume" / "test" / "t_resume" / "curves.parquet")
    assert np.allclose(c1.train_loss.values, c2.train_loss.values, atol=1e-12)
    assert np.allclose(c1.grad_norm.values, c2.grad_norm.values, atol=1e-10)
    assert res["grad_norm_mean"] == full["grad_norm_mean"]        # audit F3: float64 accumulator
    # finished runs are skipped
    assert tr.train(cfg, device=dev) is None


def test_stop_file_requeue_is_exact(tmp_path, tiny_data, monkeypatch):
    """slurm/run.slurm creates $HPTP_STOP_FILE before the time limit: the run checkpoints and exits 99, and the
    resumed run matches an uninterrupted one exactly (the path used when a forwarded signal is lost)."""
    dev = torch.device("cpu")
    full = tr.train(_cfg(tmp_path, tiny_data, "sf_full"), device=dev, dtype_override=torch.float64)
    stop = tmp_path / "stop_file"
    stop.touch()
    monkeypatch.setenv("HPTP_STOP_FILE", str(stop))
    cfg = _cfg(tmp_path, tiny_data, "sf")
    with pytest.raises(SystemExit) as e:
        tr.train(cfg, device=dev, dtype_override=torch.float64)
    assert e.value.code == tr.REQUEUE_EXIT
    tr._Stop.flag = False
    stop.unlink()                                   # run.slurm removes it when the requeued task starts
    res = tr.train(cfg, device=dev, dtype_override=torch.float64)
    assert res["steps_done"] == 30 and res["val_loss"] == pytest.approx(full["val_loss"], abs=1e-12)


def test_snapshots_and_coord_logging(tmp_path, tiny_data):
    r = tr.train(_cfg(tmp_path, tiny_data, "snap", snapshots="0.1,0.5,1.0", snapshot_dtype="bf16",
                      snapshot_opt=True, coord_probe_len=16), device=torch.device("cpu"))
    run = tmp_path / "runs_snap" / "test" / "t_snap"
    snaps = sorted(p.name for p in (run / "snapshots").iterdir())
    assert snaps == ["n0000003.pt", "n0000015.pt", "n0000030.pt"] and r["n_snapshots"] == 3
    last = torch.load(run / "snapshots" / "n0000030.pt", weights_only=False)
    assert last["model"]["wte.weight"].dtype == torch.bfloat16 and "opt" in last
    assert "opt" not in torch.load(run / "snapshots" / "n0000003.pt", weights_only=False)
    c = pd.read_parquet(run / "coords.parquet")
    assert c.n_updates.iloc[0] == 0 and c.rms_dh.iloc[0] == 0.0 and c.n_updates.iloc[-1] == 30
    assert {1, 2, 4, 8, 16}.issubset(set(c.n_updates)) and (c.rms_dh.iloc[1:] > 0).all()
    assert np.isfinite(c.upd_rms_hidden_w.iloc[-1]) and 0.0 <= c.eps_frac_hidden_w.iloc[-1] <= 1.0
    b = pd.read_parquet(run / "coord_blocks.parquet")
    assert len(b) == 4 * len(c) and set(b.block) == {0, 1, 2, 3}


def test_grad_clip_bookkeeping(tmp_path, tiny_data):
    r = tr.train(_cfg(tmp_path, tiny_data, "clip", grad_clip=1e-3), device=torch.device("cpu"))
    assert r["frac_clipped"] == pytest.approx(1.0)        # every step exceeds a tiny threshold
    r2 = tr.train(_cfg(tmp_path, tiny_data, "noclip"), device=torch.device("cpu"))
    assert r2["frac_clipped"] == 0.0 and r2["grad_norm_max"] > 0
