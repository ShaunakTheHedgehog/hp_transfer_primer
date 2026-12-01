"""Train one run of the CompleteP experiments (single GPU, or CPU/MPS for tests and smoke runs).

    python -m hptp.train --config slurm/configs/s3/A1_mig.jsonl --index 7
    python -m hptp.train --json '{"run_id": "...", ...}'

A run is fully described by a RunConfig (one JSON line). Outputs:
    $HPTP_RESULTS/<phase>/<run_id>.parquet        one row: config + size + final metrics (marks the run done)
    $HPTP_RUNS/<phase>/<run_id>/curves.parquet     logged training/eval curves
    $HPTP_RUNS/<phase>/<run_id>/ckpt.pt            checkpoint for resuming (deleted when the run finishes)
Exit code 99 means "checkpointed after SIGUSR1/SIGTERM, please requeue".
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, fields

import numpy as np
import pandas as pd
import torch

from hptp import param_tables as pt
from hptp.data import BatchStream, TokenData
from hptp.flops import flops_per_token, lr_factor, run_size, warmup_steps
from hptp.models.prelN_gpt import ModelConfig, PreLNGPT
from hptp.optim.groups import describe, make_adamw

REQUEUE_EXIT = 99
A100_BF16_PEAK = 312e12


@dataclass
class RunConfig:
    run_id: str
    phase: str
    scheme: str
    N: int
    L: int
    eta: float
    ladder: str = "A"
    d_head: int = 64
    n_base: int = 256
    l_base: int = 2
    vocab_size: int = 50304
    seq_len: int = 2048
    sigma: float = 0.02
    seed: int = 0
    data_seed: int | None = None          # default: same as seed
    tpp: float = 20.0
    tokens: int | None = None             # fixed token budget instead of tpp
    batch_size: int | None = None         # None -> Eq. 46
    micro_batch: int = 8
    tau_ema: float | None = 0.1407        # None or 0 -> no weight decay
    eps_base: float = 1e-16
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float | None = None
    stop_after_frac: float = 1.0          # pilots: stop early but keep the full-length schedule
    max_steps: int | None = None
    eval_points: int = 10                 # marks at each 1/eval_points of training: eval_points - 1 periodic evals
                                          # (1M tokens); the last mark is the final eval on eval_tokens_final
    eval_tokens_periodic: int = 1_000_000
    eval_tokens_final: int = 20_000_000   # the whole fixed validation split (capped at the file length)
    log_every: int = 20
    compile: bool = True
    attn_impl: str = "auto"               # auto -> flex on CUDA, sdpa elsewhere
    dtype: str = "bf16"                   # autocast dtype on CUDA; CPU/MPS run in fp32 (or fp64 for tests)
    ckpt_every_min: float = 30.0
    grad_ckpt: bool = False               # activation checkpointing (very deep models)
    kind: str = "train"
    gpu_class: str = ""
    # analysis snapshots: weights at these fractions of the schedule (n_updates = round(frac * steps)).
    # Default none, and no Suite 3 phase turns them on (notes Sec. 6.5); kept for possible later model analysis.
    snapshots: str = ""                   # "" disables, e.g. "1.0" or "0.1,0.5,1.0"
    snapshot_dtype: str = "bf16"          # "bf16" or "fp32"
    snapshot_opt: bool = False            # also save Adam's m, v (fp32) with the final snapshot
    # in-run coordinate logging on a fixed probe batch (hptp.coordlog), after 0, 1, 2, 4, ... updates and
    # every `coord_every_frac` of training
    coord_log: bool = True
    coord_probe_seqs: int = 4
    coord_probe_len: int = 256
    coord_every_frac: float = 0.05
    # gradient noise scale (McCandlish et al. 2018, App. A.1, two-batch estimator): record |g_b|^2 of the first
    # micro-batch (b = micro sequences) and |g_B|^2 of the full batch every step; needs accum >= 2. Read-only:
    # training is unchanged.
    noise_log: bool = True
    wandb: bool = False
    data_dir: str = ""
    runs_dir: str = ""
    results_dir: str = ""
    notes: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    def model_config(self, attn_impl: str) -> ModelConfig:
        return ModelConfig(n_embd=self.N, n_layer=self.L, scheme=self.scheme, d_head=self.d_head,
                           n_base=self.n_base, l_base=self.l_base, vocab_size=self.vocab_size,
                           seq_len=self.seq_len, sigma=self.sigma, attn_impl=attn_impl)


def _paths(cfg: RunConfig):
    data_dir = cfg.data_dir or os.environ.get("HPTP_DATA", "")
    runs = cfg.runs_dir or os.environ.get("HPTP_RUNS", "runs")
    res = cfg.results_dir or os.environ.get("HPTP_RESULTS", "results/raw")
    run_dir = os.path.join(runs, cfg.phase, cfg.run_id)
    res_file = os.path.join(res, cfg.phase, cfg.run_id + ".parquet")
    return data_dir, run_dir, res_file


def _git_commit() -> str:
    if os.environ.get("HPTP_GIT_COMMIT"):
        return os.environ["HPTP_GIT_COMMIT"]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                       cwd=os.path.dirname(os.path.abspath(__file__))).decode().strip()
    except Exception:
        return ""


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _Stop:
    flag = False


def _install_signal_handlers():
    def h(signum, frame):
        print(f"[signal {signum}] will checkpoint at the next step boundary", flush=True)
        _Stop.flag = True
    for s in (signal.SIGUSR1, signal.SIGTERM):
        try:
            signal.signal(s, h)
        except Exception:
            pass


@torch.no_grad()
def evaluate(model, data: TokenData, n_tokens: int, micro: int, device, autocast) -> float:
    tot, n = 0.0, 0
    for arr in data.val_batches(n_tokens, micro):
        seqs = torch.from_numpy(arr).to(device)
        with autocast():
            _, loss = model(seqs[:, :-1], seqs[:, 1:])
        k = seqs[:, 1:].numel()
        tot += loss.float().item() * k
        n += k
    return tot / max(n, 1)


def train(cfg: RunConfig, *, force: bool = False, device=None, dtype_override=None) -> dict | None:
    data_dir, run_dir, res_file = _paths(cfg)
    if os.path.exists(res_file) and not force:
        print(f"[skip] {cfg.run_id} already done: {res_file}", flush=True)
        return None
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.dirname(res_file), exist_ok=True)
    device = device or pick_device()
    cuda = device.type == "cuda"
    attn_impl = cfg.attn_impl if cfg.attn_impl != "auto" else ("flex" if cuda else "sdpa")
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    param_dtype = dtype_override or torch.float32

    # ---- sizing
    size = run_size(cfg.N, cfg.L, tpp=cfg.tpp, T=cfg.seq_len, vocab=cfg.vocab_size, tokens=cfg.tokens,
                    batch_size=cfg.batch_size)
    steps, B, T = size["steps"], size["batch_size"], cfg.seq_len
    micro = min(cfg.micro_batch, B)
    while B % micro:
        micro -= 1
    accum = B // micro
    warm = warmup_steps(steps, B * T)
    stop_step = min(steps, math.ceil(cfg.stop_after_frac * steps), cfg.max_steps or steps)
    lam = pt.lambda_from_tau(cfg.tau_ema, cfg.eta, steps)
    data_seed = cfg.seed if cfg.data_seed is None else cfg.data_seed

    # ---- model, optimizer
    model = PreLNGPT(cfg.model_config(attn_impl), seed=cfg.seed).to(device=device, dtype=param_dtype)
    model.grad_ckpt = cfg.grad_ckpt
    opt = make_adamw(model, eta=cfg.eta, eps=cfg.eps_base, lam=lam, betas=(cfg.beta1, cfg.beta2))
    params = [p for p in model.parameters()]
    fwd = torch.compile(model) if (cfg.compile and cuda) else model
    if cuda and cfg.dtype == "bf16":
        autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    else:
        autocast = contextlib.nullcontext

    # ---- state (fresh or resumed)
    ckpt_path = os.path.join(run_dir, "ckpt.pt")
    st = dict(step=0, curves=[], coords=[], coord_blocks=[], gn_sum=0.0, gn_max=0.0, n_over_1=0, n_clipped=0,
              n_spikes=0, loss_ema=None, diverged=False, train_secs=0.0, noise_win=[0.0, 0.0, 0.0])
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        st = ck["state"]
        st.setdefault("coords", [])
        st.setdefault("coord_blocks", [])
        print(f"[resume] {cfg.run_id} from step {st['step']}", flush=True)

    def save_ckpt():
        tmp = ckpt_path + ".tmp"
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), state=st, cfg=asdict(cfg)), tmp)
        os.replace(tmp, ckpt_path)

    data = TokenData(data_dir, T)
    order = data.order(data_seed, steps * B)
    eval_steps = {min(steps - 1, int(round(steps * k / cfg.eval_points))) for k in range(1, cfg.eval_points + 1)}
    fpt = flops_per_token(cfg.N, cfg.L, T, cfg.vocab_size)

    # ---- analysis snapshots and in-run coordinate logging (both keyed by n = number of updates done)
    snap_dir = os.path.join(run_dir, "snapshots")
    snap_at = sorted({max(1, int(round(float(f) * steps))) for f in cfg.snapshots.split(",") if f.strip()})
    snap_at = [n for n in snap_at if n <= stop_step]
    snap_dtype = torch.bfloat16 if cfg.snapshot_dtype == "bf16" else torch.float32

    def save_snapshot(n):
        os.makedirs(snap_dir, exist_ok=True)
        p = os.path.join(snap_dir, f"n{n:07d}.pt")
        if os.path.exists(p):
            return
        d = dict(n_updates=n, frac=n / steps, cfg=asdict(cfg),
                 model={k: v.detach().to("cpu", snap_dtype) for k, v in model.state_dict().items()})
        if cfg.snapshot_opt and n == snap_at[-1]:
            d["opt"] = opt.state_dict()
        torch.save(d, p + ".tmp")
        os.replace(p + ".tmp", p)

    coord_at = set()
    probe = None
    if cfg.coord_log:
        k = 1
        coord_at = {0}
        while k <= stop_step:
            coord_at.add(k)
            k *= 2
        every = max(1, int(round(cfg.coord_every_frac * steps)))
        coord_at |= set(range(every, stop_step + 1, every)) | {stop_step}
        from hptp.coordlog import Probe
        pv = next(data.val_batches(cfg.coord_probe_seqs * T, cfg.coord_probe_seqs))
        x_probe = torch.from_numpy(pv[:, :min(cfg.coord_probe_len, T)]).to(device)
        probe = Probe(cfg.model_config(attn_impl), cfg.seed, x_probe, device=device, param_dtype=param_dtype,
                      autocast=autocast)

    def log_coords(n):
        s, blocks = probe.measure(model, opt if n > 0 else None)
        st["coords"].append(dict(n_updates=n, tokens=n * B * T, **s))
        st["coord_blocks"].extend(dict(n_updates=n, **b) for b in blocks)

    if probe is not None and st["step"] == 0 and not st["coords"]:
        log_coords(0)

    wb = None
    if cfg.wandb:
        try:
            import wandb
            wb = wandb.init(project="hp_transfer_primer", name=cfg.run_id, group=cfg.phase, dir=run_dir,
                            mode="offline", config={**asdict(cfg), **size, "lambda": lam}, resume="allow",
                            id=cfg.run_id.replace("/", "_"))
        except Exception as e:  # pragma: no cover
            print(f"[wandb disabled] {e}", flush=True)

    print(f"[start] {cfg.run_id}: N={cfg.N} L={cfg.L} {cfg.scheme} eta=2^{math.log2(cfg.eta):+.2f} "
          f"P_total={size['P_total']/1e6:.1f}M tokens={size['tokens']/1e9:.3f}B B={B} micro={micro} "
          f"steps={steps} (stop {stop_step}) warm={warm} lambda={lam:.3g} attn={attn_impl} dev={device}",
          flush=True)
    for g in describe(opt):
        print(f"   group {g['name']:<9} n={g['n']:>10,} lr_mult={g['lr_mult']:.4g} eps={g['eps']:.3g} "
              f"wd={g['weight_decay']:.3g}", flush=True)

    _install_signal_handlers()
    stop_file = os.environ.get("HPTP_STOP_FILE", "")      # created by slurm/run.slurm before the time limit
    stream = BatchStream(data, order, B, micro, st["step"], stop_step, device)
    t_last_ckpt = time.time()
    t0 = time.time()
    acc_dtype = torch.float32 if device.type == "mps" else torch.float64   # MPS has no float64
    gn_sum = torch.zeros((), device=device, dtype=acc_dtype)
    gn_max = torch.zeros((), device=device)
    n_over1 = torch.zeros((), device=device)
    n_clip = torch.zeros((), device=device)
    max_norm = cfg.grad_clip if cfg.grad_clip else float("inf")
    noise_on = bool(cfg.noise_log) and accum >= 2
    # current logging window: [sum of |g_b|^2, sum of |g_B|^2, number of steps]; carried across a requeue
    noise_win = torch.tensor(st.get("noise_win", [0.0, 0.0, 0.0]), device=device, dtype=acc_dtype)
    requeue = False
    t = st["step"] - 1               # so steps_done = t + 1 is right even if no step runs
    step_at_t0 = st["step"]

    for t, mbs in stream:
        f = lr_factor(t, steps, warm)
        for g in opt.param_groups:
            g["lr"] = cfg.eta * f * g["lr_mult"]
        loss_acc = torch.zeros((), device=device)
        s_b = None
        for i_mb, (x, y) in enumerate(mbs):
            with autocast():
                _, loss = fwd(x, y)
            (loss / accum).backward()
            loss_acc += loss.detach().float()
            if noise_on and i_mb == 0:
                # the accumulated gradient now holds g_b / accum, with g_b the mean-loss gradient of b = micro seqs
                s_b = _sq_norm([p.grad for p in params if p.grad is not None]) * accum ** 2
        gnorm = torch.nn.utils.clip_grad_norm_(params, max_norm)   # pre-clip total norm
        if s_b is not None:
            noise_win += torch.stack([s_b.to(acc_dtype), gnorm.detach().to(acc_dtype) ** 2,
                                      torch.ones((), device=device, dtype=acc_dtype)])
        opt.step()
        opt.zero_grad(set_to_none=True)
        if t == step_at_t0:
            _install_signal_handlers()                    # again after the first (compiled) step, in case a
                                                          # library replaced our handler during compilation
        if stop_file and not _Stop.flag and os.path.exists(stop_file):
            print(f"[stop file] {stop_file}: will checkpoint now", flush=True)
            _Stop.flag = True
        if (t + 1) in coord_at:
            log_coords(t + 1)
        if (t + 1) in snap_at:
            save_snapshot(t + 1)
        gnf = gnorm.detach().float()
        gn_sum += gnf.to(acc_dtype)
        gn_max = torch.maximum(gn_max, gnf)
        n_over1 += (gnf > 1.0).float()
        if cfg.grad_clip:
            n_clip += (gnf > cfg.grad_clip).float()

        last = (t == stop_step - 1)
        if t % cfg.log_every == 0 or last or t in eval_steps:
            lv = loss_acc.item() / accum
            gv = gnf.item()
            row = dict(step=t, tokens=(t + 1) * B * T, lr=cfg.eta * f, train_loss=lv, grad_norm=gv,
                       wall=st["train_secs"] + time.time() - t0)   # differences give throughput without compile
            if noise_on:
                nw = noise_win.tolist()
                if nw[2] > 0:       # window means of |g_b|^2 and |g_B|^2 since the previous logged row
                    row.update(noise_sb=nw[0] / nw[2], noise_sB=nw[1] / nw[2], noise_n=int(nw[2]))
                noise_win.zero_()
            # diverged = the loss became non-finite (user decision 2026-11-28); a run whose loss is finite but
            # large (e.g. ~18.8 at init for sigma = 2^-2) keeps training and reports its final validation loss
            if not math.isfinite(lv):
                st["diverged"] = True
                st["curves"].append(row)
                print(f"[diverged] step {t} loss {lv}", flush=True)
                break
            if st["loss_ema"] is not None and t > warm and lv > 1.1 * st["loss_ema"]:
                st["n_spikes"] += 1
            st["loss_ema"] = lv if st["loss_ema"] is None else 0.9 * st["loss_ema"] + 0.1 * lv
            if t in eval_steps and not last:
                row["val_loss"] = evaluate(fwd, data, cfg.eval_tokens_periodic, micro, device, autocast)
            st["curves"].append(row)
            el = st["train_secs"] + time.time() - t0
            tok_s = (t + 1 - step_at_t0) * B * T / max(time.time() - t0, 1e-9)
            if wb is not None:
                wb.log({**row, "tok_per_s": tok_s}, step=t)
            if t % (cfg.log_every * 10) == 0 or last:
                print(f"  step {t:>6}/{steps} loss {lv:.4f} gnorm {gv:.3g} lr {cfg.eta*f:.3g} "
                      f"tok/s {tok_s:,.0f} elapsed {el/60:.1f}m", flush=True)
        if _Stop.flag or (time.time() - t_last_ckpt) > 60 * cfg.ckpt_every_min:
            st["gn_sum"] += gn_sum.item()
            st["gn_max"] = max(st["gn_max"], gn_max.item())
            st["n_over_1"] += int(n_over1.item())
            st["n_clipped"] += int(n_clip.item())
            st["train_secs"] += time.time() - t0
            st["step"] = t + 1
            st["noise_win"] = noise_win.tolist()
            gn_sum.zero_(); gn_max.zero_(); n_over1.zero_(); n_clip.zero_()
            t0, step_at_t0 = time.time(), t + 1
            save_ckpt()
            t_last_ckpt = time.time()
            if _Stop.flag:
                requeue = True
                break

    if requeue:
        print(f"[checkpointed] {cfg.run_id} at step {st['step']}; exiting for requeue", flush=True)
        if wb is not None:
            wb.finish()
        sys.exit(REQUEUE_EXIT)

    # ---- finish
    steps_done = (t + 1) if not st["diverged"] else t
    st["train_secs"] += time.time() - t0
    gn_total = st["gn_sum"] + gn_sum.item()
    n_steps_stats = max(steps_done, 1)
    val = float("nan") if st["diverged"] else evaluate(fwd, data, cfg.eval_tokens_final, micro, device, autocast)
    if not st["diverged"] and not math.isfinite(val):
        st["diverged"] = True
    curves = pd.DataFrame(st["curves"])
    if len(curves):
        tail = curves.train_loss.iloc[max(0, int(0.95 * len(curves))):]
        final_train = float(tail.mean())
    else:
        final_train = float("nan")
    done_tokens = steps_done * B * T
    tok_s = done_tokens / max(st["train_secs"], 1e-9)
    row = {**asdict(cfg), **{f"size_{k}": v for k, v in size.items()},
           "micro": micro, "accum": accum, "warmup": warm, "stop_step": stop_step, "lambda": lam,
           "attn_impl_used": attn_impl, "device": str(device),
           "gpu_name": torch.cuda.get_device_name(0) if cuda else "",
           "torch": torch.__version__, "git": _git_commit(),
           "steps_done": steps_done, "tokens_done": done_tokens, "diverged": bool(st["diverged"]),
           "val_loss": val, "final_train_loss": final_train,
           "grad_norm_mean": gn_total / n_steps_stats, "grad_norm_max": max(st["gn_max"], gn_max.item()),
           "frac_gn_over_1": (st["n_over_1"] + n_over1.item()) / n_steps_stats,
           "frac_clipped": (st["n_clipped"] + n_clip.item()) / n_steps_stats,
           "n_spikes": st["n_spikes"], "train_secs": st["train_secs"], "tok_per_s": tok_s,
           "mfu_a100": fpt * tok_s / A100_BF16_PEAK,
           "peak_mem_gb": (torch.cuda.max_memory_allocated() / 2**30) if cuda else float("nan"),
           "tok_per_s_steady": _steady_rate(st["curves"], B * T),
           "n_snapshots": len([n for n in snap_at if n <= steps_done]), "n_coord_points": len(st["coords"])}
    row.update(noise_summary(st["curves"], stop_step, B, micro if noise_on else None, bool(st["diverged"])))
    if st["coords"]:
        last_c = st["coords"][-1]
        row.update({f"coord_{k}": v for k, v in last_c.items() if k not in ("n_updates", "tokens")})
        pd.DataFrame(st["coords"]).to_parquet(os.path.join(run_dir, "coords.parquet"))
        pd.DataFrame(st["coord_blocks"]).to_parquet(os.path.join(run_dir, "coord_blocks.parquet"))
    for k in ("data_seed", "tokens", "batch_size", "grad_clip", "tau_ema", "max_steps"):
        if row[k] is None:
            row[k] = np.nan
    curves.to_parquet(os.path.join(run_dir, "curves.parquet"))
    pd.DataFrame([row]).to_parquet(res_file)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    if wb is not None:
        wb.summary.update({"val_loss": val, "diverged": st["diverged"]})
        wb.finish()
    print(f"[mem] peak {row['peak_mem_gb']:.2f} GiB; steady {row['tok_per_s_steady']:,.0f} tok/s", flush=True)
    print(f"[done] {cfg.run_id} val_loss={val:.4f} diverged={st['diverged']} "
          f"{st['train_secs']/60:.1f} min, {tok_s:,.0f} tok/s, MFU(A100) {row['mfu_a100']:.1%}", flush=True)
    return row


def _sq_norm(tensors) -> torch.Tensor:
    """Sum of squares of all entries (fp32), one fused kernel where available."""
    if hasattr(torch, "_foreach_norm"):
        return torch.stack(torch._foreach_norm(tensors)).float().pow(2).sum()
    return sum(t.float().pow(2).sum() for t in tensors)


def noise_estimates(s_b: float, s_B: float, b: int, B: int):
    """McCandlish et al. 2018, App. A.1. With E|g_b|^2 = |G|^2 + tr(Sigma)/b (b = sequences in the batch):
        |G|^2     = (B s_B - b s_b) / (B - b)
        tr(Sigma) = (s_b - s_B) / (1/b - 1/B)
        B_simple  = tr(Sigma) / |G|^2          (in sequences; NaN unless both estimates are positive and finite)"""
    G2 = (B * s_B - b * s_b) / (B - b)
    tr = (s_b - s_B) / (1.0 / b - 1.0 / B)
    ok = math.isfinite(G2) and math.isfinite(tr) and G2 > 0 and tr > 0
    return G2, tr, (tr / G2 if ok else float("nan"))


def noise_bcrit(bsimple_tenths, B: float) -> tuple[float, int]:
    """Critical-batch estimate for a whole run from its per-tenth B_simple (analysis only; recipe Sec. 12, A1 batch
    check). McCandlish et al. 2018: at batch B, each unit of progress costs dS = dS_min (1 + B_noise / B) steps and
    dE_min = B_noise dS_min examples at the minimum, so B_crit = E_min / S_min = sum B_noise dS_min / sum dS_min. Every
    tenth has the same number of steps, so its share of S_min is proportional to w = 1 / (1 + B_simple / B), and
        B_crit ~ sum_k w_k B_simple_k / sum_k w_k.
    Tenths whose B_simple is not finite (the estimate failed there: |G|^2 or tr(Sigma) came out <= 0) are dropped.
    Returns (estimate, number of tenths dropped); NaN if none is left. Uses B_simple as the noise scale (the
    paper's B_noise needs the Hessian) and a single seed, so it is a rough proxy."""
    v = np.asarray(bsimple_tenths, dtype=float)
    ok = np.isfinite(v) & (v > 0)
    if not ok.any():
        return float("nan"), int((~ok).sum())
    w = 1.0 / (1.0 + v[ok] / B)
    return float(np.sum(w * v[ok]) / np.sum(w)), int((~ok).sum())


def noise_summary(curves: list, n_steps: int, B: int, b: int | None, diverged: bool = False) -> dict:
    """Noise-scale columns for the result row. Window means are combined step-weighted before the ratio is taken
    (ratio of means, as McCandlish recommends). `_late` = second half of training; `_f10` .. `_f100` = each tenth."""
    keys = ["noise_G2_late", "noise_trS_late", "noise_Bsimple_late"] + \
           [f"noise_Bsimple_f{10 * k}" for k in range(1, 11)]
    out = {k: float("nan") for k in keys}
    out["noise_b"] = b if b else float("nan")
    rows = [r for r in curves if r.get("noise_n")]
    if not b or not rows or diverged:          # a diverged run's last window is not finite: report NaN
        return out

    def est(sel):
        n = sum(r["noise_n"] for r in sel)
        if n == 0:
            return (float("nan"),) * 3
        sb = sum(r["noise_sb"] * r["noise_n"] for r in sel) / n
        sB = sum(r["noise_sB"] * r["noise_n"] for r in sel) / n
        return noise_estimates(sb, sB, b, B)

    out["noise_G2_late"], out["noise_trS_late"], out["noise_Bsimple_late"] = \
        est([r for r in rows if r["step"] >= n_steps / 2])
    for k in range(1, 11):
        sel = [r for r in rows if (k - 1) * n_steps / 10 <= r["step"] < k * n_steps / 10]
        out[f"noise_Bsimple_f{10 * k}"] = est(sel)[2]
    return out


def _steady_rate(curves: list, tokens_per_step: int) -> float:
    """Tokens/s over the second half of the logged rows (excludes compilation and warm-up of the first steps)."""
    rows = [r for r in curves if "wall" in r]
    if len(rows) < 4:
        return float("nan")
    a, b = rows[len(rows) // 2], rows[-1]
    dt = b["wall"] - a["wall"]
    return (b["step"] - a["step"]) * tokens_per_step / dt if dt > 0 else float("nan")


def load_config(path: str | None, index: int | None, js: str | None) -> RunConfig:
    if js:
        return RunConfig.from_dict(json.loads(js))
    with open(path) as f:
        lines = [l for l in f if l.strip()]
    return RunConfig.from_dict(json.loads(lines[index]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--index", type=int)
    ap.add_argument("--json")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.index, a.json)
    train(cfg, force=a.force)


if __name__ == "__main__":
    main()
