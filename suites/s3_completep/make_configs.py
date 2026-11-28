"""Write one JSONL config file per (phase, GPU class) for Suite 3 (CompleteP Fig. 3 replica).

    python suites/s3_completep/make_configs.py A1            # -> slurm/configs/s3/A1_{mig,gpu40,full}.jsonl
    python suites/s3_completep/make_configs.py smoke smoke_coord --out slurm/configs/s3_local
    python suites/s3_completep/make_configs.py A2 --from results/s3/A1.parquet   (follow-ups, see select_followups)

Every line is a full hptp.train.RunConfig / hptp.coordcheck.CoordConfig. Paths are left empty so they come from
$HPTP_DATA, $HPTP_RUNS, $HPTP_RESULTS at run time (set in slurm/della_env.sh or the shell).

Phases (order of work: notes/suite03_completep.md Sec. 6.0)
  smoke, smoke_coord        local Mac checks at tiny scale (N = 64, seq 256, TinyStories tokens), Fig. 3 style
  smoke_f2                  local: Fig. 2-style mini ladder (fixed tokens and batch, lambda = 0, no clipping),
                            eta sweep plus a small sigma sweep
  smoke_cdepth, smoke_cwidth  local: coordinate-check sweeps over depth (N = 64) and over width (L = 4) at
                            eta_base and at a larger eta, to validate the coordinate-check machinery itself
  pilot                     Della: 200-step throughput/memory runs at L in {2, 8, 16, 64, 128}
  requeue                   Della: one run killed by its time limit and resumed (checkpoint test)
  clip                      Della: grad-clip test, CompleteP and SP/µP at L in {16, 64}, eta in {2^-8, 2^-6}
  F2A0                      Fig. 2 ladder coordinate gate: N = 256, L = 2..256, B = 128, lambda = 0, eta = 2^-8
  F2eta                     Fig. 2 top row: 8 eta x L in {2..128} x 3 schemes, seed 0, 300M tokens, no clipping
  F2sigma                   Fig. 2 bottom row: 9 sigma at eta = 2^-8, seed 0
  F2seeds, F2x              follow-ups chosen from F2eta (seeds 1-2 at the 3 best eta; grid-edge extension)
  A0                        Ladder A coordinate gate with Fig. 3 settings (Eq. 46 batch, lambda from tau)
  A1                        Fig. 3 eta sweep, 7 eta x L in {2..64} x 3 schemes, seed 0
  A2, A3, A1x               follow-ups chosen from A1 results (suites/s3_completep/select_followups.py)
  B1 (+ B2, B3, B1x)        fixed N/L = 32 ladder
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from hptp.flops import run_size  # noqa: E402

A_SCHEMES = ("mup", "alpha05", "completep")         # "SP/µP" = µP at m_N = 1 (identical to SP there)
B_SCHEMES = ("sp", "mup", "completep")
A_DEPTHS = (2, 4, 8, 16, 32, 64)
A_N, A_DHEAD = 256, 64
B_RUNGS = ((64, 2), (96, 3), (128, 4), (192, 6), (256, 8), (384, 12), (512, 16))
B_DHEAD = 32
ETA_GRID = tuple(2.0 ** e for e in range(-11, -4))   # 2^-11 .. 2^-5
EFFECTIVE_FLOPS = 60e12                              # assumed A100 throughput, replaced after the pilot

# Fig. 2 ladder (Table 4 rows "2 top" / "2 bottom"): 300M tokens = 1144 steps x 128 seqs x 2048, lambda = 0
F2_DEPTHS = (2, 4, 8, 16, 32, 64, 128)
F2_STEPS, F2_BATCH = 1144, 128
F2_TOKENS = F2_STEPS * F2_BATCH * 2048
F2_ETA_GRID = tuple(2.0 ** e for e in range(-11, -3))    # 2^-11 .. 2^-4 (paper's figure: 2^-10 .. 2^-5)
F2_SIGMA_GRID = tuple(2.0 ** e for e in range(-10, -1))  # 2^-10 .. 2^-2 (read off the paper's figure)
F2_SIGMA_ETA = 2.0 ** -8                                 # Table 4: eta = 2E-08 for the sigma row

# Gradient clipping (notes Sec. 7): none for the Fig. 2 ladder (closest to the theory). Ladder A / B (Fig. 3)
# use FIG3_CLIP for every scheme; provisional until the smoke test and the Della pilot compare clip vs none.
FIG3_CLIP = 1.0


def run_id(phase, scheme, N, L, eta, seed, clip=None, extra="", sigma=None):
    s = f"{phase}_{scheme}_N{N}_L{L}_lr{math.log2(eta):+.1f}"
    if sigma is not None and abs(sigma - 0.02) > 1e-12:
        s += f"_sig{math.log2(sigma):+.1f}"
    s += f"_s{seed}"
    if clip:
        s += f"_clip{clip:g}"
    return s + extra


def a100_hours(N, L, d=None, **kw):
    size = run_size(N, L, **kw)
    return size["hw_flops"] / (EFFECTIVE_FLOPS * 3600)        # hardware FLOPs (Eq. 46 uses the paper count)


def gpu_class(est_h, L):
    if est_h <= 0.7:
        return "mig"
    if est_h <= 8.0:
        return "gpu40"
    return "full"


MICRO = {"mig": 2, "gpu40": 8, "full": 4}

# Fig. 2 ladder hardware, from the Della probes of 2026-11-28 (notes/suite03_recipe.md, run log):
#   L -> (GPU class, micro-batch, gradient checkpointing, steady tokens/s). "mig" = 1g.10gb slice,
#   "full" = whole A100 40GB (constraint nomig&gpu40; the "gpu40" class can land on slow 3g.40gb MIG slices).
#   Measured: L=2 (mig, micro 2: 131k), L=32 (mig, micro 4: 34k), L=64 (full, micro 16: 121k), L=128 (full,
#   micro 8, no grad checkpointing: 57k at 24.8 GB; with it 27.6k; micro 16 without it runs out of memory).
#   L=64 uses micro 8 (14.9 GB, 110k) rather than 16 (28.5 GB, 121k) for memory headroom.
#   L=32 on a whole A100 (micro 16) runs 224k, but uses ~7x the hardware of a 1g.10gb slice: kept on MIG.
#   L=4/8/16 are conservative interpolations. Time limit = 3 x expected training hours + 1 h (compile, the 20M-token
#   final eval and 10 periodic evals, slow nodes); still well under Della's 24 h gpu-short QOS. Requeue covers overruns.
F2_HW = {2: ("mig", 4, False, 120e3), 4: ("mig", 4, False, 90e3), 8: ("mig", 4, False, 65e3),
         16: ("mig", 4, False, 45e3), 32: ("mig", 4, False, 34e3), 64: ("full", 8, False, 110e3),
         128: ("full", 8, False, 55e3)}


def f2_hardware(L, tokens):
    cls, micro, ckpt, tps = F2_HW[L]
    return cls, micro, ckpt, 3.0 * tokens / tps / 3600 + 1.0


def train_cfg(phase, scheme, N, L, eta, seed, *, ladder, d_head, n_base, l_base, clip=None, **over):
    est = a100_hours(N, L, tokens=over.get("tokens"), T=over.get("seq_len", 2048),
                     batch_size=over.get("batch_size"))
    notes = f"est_a100_h={est:.2f}"
    if ladder == "F2" and "gpu_class" not in over and L in F2_HW:
        cls, micro, ckpt, tlim = f2_hardware(L, over["tokens"])
        notes += f";tlim_h={tlim:.2f}"
    else:
        cls = over.pop("gpu_class", None) or gpu_class(est, L)
        micro = MICRO.get(cls, 4) if not (cls == "gpu40" and L >= 64) else 4
        ckpt = bool(L >= 128)
    d = dict(run_id=run_id(phase, scheme, N, L, eta, seed, clip, sigma=over.get("sigma")), phase=phase,
             ladder=ladder, scheme=scheme,
             N=N, L=L, d_head=d_head, n_base=n_base, l_base=l_base, eta=eta, seed=seed, grad_clip=clip,
             micro_batch=micro, gpu_class=cls, grad_ckpt=ckpt, kind="train", notes=notes)
    d.update(over)
    d.setdefault("snapshots", "")       # no saved models (notes Sec. 6.5); resume checkpoints are separate
    return d


def coord_cfg(phase, scheme, N, L, seed, *, ladder, d_head, n_base, l_base, eta=2.0 ** -8, **over):
    """10-step coordinate gate with the ladder's own settings (pass batch, lam, grad_clip, sigma via over)."""
    tag = f"_lr{math.log2(eta):+.1f}" if abs(eta - 2.0 ** -8) > 1e-12 else ""
    d = dict(run_id=f"{phase}_{scheme}_N{N}_L{L}{tag}_s{seed}", phase=phase, ladder=ladder, scheme=scheme,
             N=N, L=L, d_head=d_head, n_base=n_base, l_base=l_base, eta=eta, seed=seed, sigma=0.02, batch=4,
             micro=4, steps=10, kind="coord", gpu_class="gpu40", grad_ckpt=bool(L >= 64))
    d.update(over)
    return d


def ladder_coord_settings(N, L, ladder):
    """The ladder's own batch, weight decay and clipping for a coordinate gate at size (N, L)."""
    if ladder == "F2":
        return dict(batch=F2_BATCH, lam=0.0, grad_clip=None)
    from hptp.param_tables import lambda_from_tau
    s = run_size(N, L)
    return dict(batch=s["batch_size"], lam=lambda_from_tau(0.1407, 2.0 ** -8, s["steps"]), grad_clip=FIG3_CLIP)


A_BASE = dict(ladder="A", d_head=A_DHEAD, n_base=A_N, l_base=2)
A_KW = dict(A_BASE, clip=FIG3_CLIP)
B_KW = dict(ladder="B", d_head=B_DHEAD, n_base=64, l_base=2, clip=FIG3_CLIP)
F2_KW = dict(ladder="F2", d_head=A_DHEAD, n_base=A_N, l_base=2, tokens=F2_TOKENS, batch_size=F2_BATCH,
             tau_ema=None)


def phase_configs(phase: str, args) -> list[dict]:
    out = []
    if phase == "smoke":
        sm = dict(ladder="smoke", d_head=16, n_base=64, l_base=2)
        common = dict(seq_len=256, batch_size=16, micro_batch=8, tokens=2_000_000, eval_points=4,
                      eval_tokens_periodic=50_000, eval_tokens_final=300_000, log_every=10, compile=False,
                      gpu_class="local", snapshots="")
        for clip in (None, 1.0):
            for L in (2, 4, 8):
                for scheme in A_SCHEMES:
                    for e in (-10, -8, -6):
                        d = train_cfg("smoke", scheme, 64, L, 2.0 ** e, 0, clip=clip, **sm, **common)
                        d["micro_batch"] = 8
                        out.append(d)
    elif phase == "smoke_f2":
        # Fig. 2-style mini ladder: fixed tokens and batch, lambda = 0, no clipping; eta row + small sigma row
        sm = dict(ladder="smoke_f2", d_head=16, n_base=64, l_base=2)
        common = dict(seq_len=256, batch_size=16, micro_batch=8, tokens=1_000_000, tau_ema=None, eval_points=4,
                      eval_tokens_periodic=50_000, eval_tokens_final=300_000, log_every=10, compile=False,
                      gpu_class="local", snapshots="")
        for L in (2, 4, 8, 16):
            for scheme in (A_SCHEMES if L != 2 else ("mup",)):
                for e in (-10, -8, -6, -4):
                    d = train_cfg("smoke_f2", scheme, 64, L, 2.0 ** e, 0, **sm, **common)
                    d["micro_batch"] = 8
                    if L == 2:
                        d["notes"] += ";shared_base"
                    out.append(d)
                for sg in (-8, -4):
                    d = train_cfg("smoke_f2", scheme, 64, L, 2.0 ** -8, 0, sigma=2.0 ** sg, **sm, **common)
                    d["micro_batch"] = 8
                    d["notes"] += ";sigma_row" + (";shared_base" if L == 2 else "")
                    out.append(d)
    elif phase in ("smoke_cdepth", "smoke_cwidth"):
        # validate the coordinate-check machinery: depth sweep at N = 64, width sweep at L = 4, each at eta_base
        # and at a larger eta (2^-5); seq 128, batch 16, 10 steps, fp32
        sm = dict(ladder="smoke", d_head=16, n_base=64, l_base=2, seq_len=128, dtype="fp32", gpu_class="local",
                  grad_ckpt=False, batch=16, micro=16, lam=0.0)
        if phase == "smoke_cdepth":
            grid = [(64, L) for L in (2, 4, 8, 16, 32, 64, 128)]
            schemes = A_SCHEMES
        else:
            grid = [(N, 4) for N in (32, 64, 128, 256, 512)]
            schemes = ("sp", "mup", "completep")
        for N, L in grid:
            for scheme in schemes:
                for e in (-8, -5):
                    for seed in (0, 1):
                        out.append(coord_cfg(phase, scheme, N, L, seed, eta=2.0 ** e, **sm))
    elif phase == "smoke_coord":
        for L in (2, 4, 8, 16, 32, 64, 128):
            for scheme in A_SCHEMES:
                for seed in (0, 1):
                    out.append(coord_cfg("smoke_coord", scheme, 64, L, seed, ladder="smoke", d_head=16,
                                         n_base=64, l_base=2, seq_len=128, dtype="fp32",
                                         gpu_class="local", grad_ckpt=False))
    elif phase == "pilot":
        # 200 steps with the exact Fig. 2 settings on the GPU class each depth gets in F2eta (MIG up to L = 32,
        # 40 GB A100 above): measures speed and memory before the overnight sweep
        for L in (2, 32, 64, 128):
            out.append(train_cfg("pilot", "completep", A_N, L, 2.0 ** -8, 0, max_steps=200, eval_points=1,
                                 eval_tokens_final=2_000_000, snapshots="", **F2_KW))
    elif phase == "mbprobe":
        # micro-batch probe: 60 steps with F2 settings; speed and peak memory per micro-batch size (OOM = too big)
        for L, cls, micros in ((32, "mig", (2, 4, 8)), (64, "gpu40", (4, 8, 16, 32)), (128, "gpu40", (4, 8, 16, 32))):
            for mb in micros:
                d = train_cfg("mbprobe", "completep", A_N, L, 2.0 ** -8, 0, max_steps=60, eval_points=1,
                              eval_tokens_final=200_000, log_every=5, snapshots="", coord_log=False,
                              gpu_class=cls, **F2_KW)
                d["micro_batch"] = mb
                d["run_id"] += f"_mb{mb}"
                out.append(d)
    elif phase == "mbprobe2":
        # follow-up probe on whole A100s (no MIG): L = 128 without gradient checkpointing (mbprobe: 14.7 GB at
        # micro 8 with it on), and L = 32 at micro 16 to compare against its 10 GB MIG slice
        for L, mb in ((128, 8), (128, 16), (32, 16)):
            d = train_cfg("mbprobe2", "completep", A_N, L, 2.0 ** -8, 0, max_steps=60, eval_points=1,
                          eval_tokens_final=200_000, log_every=5, snapshots="", coord_log=False,
                          gpu_class="full", grad_ckpt=False, **F2_KW)
            d["micro_batch"] = mb
            d["run_id"] += f"_mb{mb}_nockpt"
            out.append(d)
    elif phase in ("requeue", "requeue2"):
        # requeue2: same test under a new run name, so it cannot resume an old checkpoint and must hit the limit
        out.append(train_cfg(phase, "completep", A_N, 16, 2.0 ** -8, 0, max_steps=3000, ckpt_every_min=2,
                             eval_points=1, eval_tokens_final=2_000_000, gpu_class="full_short", snapshots="",
                             **A_KW))
    elif phase == "clip":
        for L, frac in ((16, 1.0), (64, 0.25)):
            for scheme in ("mup", "completep"):
                for e in (-8, -6):
                    for clip in (None, 1.0):
                        out.append(train_cfg("clip", scheme, A_N, L, 2.0 ** e, 0, clip=clip,
                                             stop_after_frac=frac, gpu_class="gpu40", snapshots="", **A_BASE))
    elif phase in ("A0", "F2A0"):
        ladder = "A" if phase == "A0" else "F2"
        for L in (2, 4, 8, 16, 32, 64, 128, 256):
            for scheme in A_SCHEMES:
                for seed in (0, 1, 2):
                    out.append(coord_cfg(phase, scheme, A_N, L, seed, **dict(A_BASE, ladder=ladder),
                                         **ladder_coord_settings(A_N, L, ladder)))
    elif phase == "F2eta":
        for L in F2_DEPTHS:
            for scheme in (A_SCHEMES if L != 2 else ("mup",)):   # all schemes coincide at L = L_base
                for eta in F2_ETA_GRID:
                    d = train_cfg(phase, scheme, A_N, L, eta, 0, **F2_KW)
                    if L == 2:
                        d["notes"] += ";shared_base"
                    out.append(d)
    elif phase == "F2sigma":
        for L in F2_DEPTHS:
            for scheme in (A_SCHEMES if L != 2 else ("mup",)):
                for sg in F2_SIGMA_GRID:
                    d = train_cfg(phase, scheme, A_N, L, F2_SIGMA_ETA, 0, sigma=sg, **F2_KW)
                    d["notes"] += ";sigma_row" + (";shared_base" if L == 2 else "")
                    out.append(d)
    elif phase == "A1":
        for L in A_DEPTHS:
            for scheme in (A_SCHEMES if L != 2 else ("mup",)):   # all schemes coincide at L = L_base
                for eta in ETA_GRID:
                    d = train_cfg("A1", scheme, A_N, L, eta, 0, **A_KW)
                    if L == 2:
                        d["notes"] += ";shared_base"
                    out.append(d)
    elif phase == "B1":
        for N, L in B_RUNGS[:-1]:
            for scheme in (B_SCHEMES if (N, L) != B_RUNGS[0] else ("mup",)):
                for eta in ETA_GRID:
                    d = train_cfg("B1", scheme, N, L, eta, 0, **B_KW)
                    if (N, L) == B_RUNGS[0]:
                        d["notes"] += ";shared_base"
                    out.append(d)
    elif phase in ("A2", "A3", "A1x", "B2", "B3", "B1x", "F2seeds", "F2x"):
        from select_followups import followups   # same folder
        out = followups(phase, args.from_results, train_cfg, A_KW=A_KW, B_KW=B_KW, F2_KW=F2_KW, A_N=A_N,
                        B_RUNGS=B_RUNGS, ETA_GRID=ETA_GRID)
    else:
        raise SystemExit(f"unknown phase {phase}")
    return out


def write(phase, cfgs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    by_cls = {}
    for d in cfgs:
        by_cls.setdefault(d.get("gpu_class", "gpu40"), []).append(d)
    paths = []
    for cls, ds in sorted(by_cls.items()):
        ds.sort(key=lambda d: -(d["N"] ** 2) * d["L"])          # biggest first
        p = os.path.join(out_dir, f"{phase}_{cls}.jsonl")
        with open(p, "w") as f:
            for d in ds:
                f.write(json.dumps(d) + "\n")
        def cost(d):
            n = d.get("notes", "")
            if "est_a100_h=" not in n:
                return 0.0
            e = float(n.split("est_a100_h=")[1].split(";")[0]) * d.get("stop_after_frac", 1.0)
            if d.get("max_steps"):
                e *= min(1.0, d["max_steps"] / run_size(d["N"], d["L"])["steps"])
            return e
        est = sum(cost(d) for d in ds)
        print(f"{p}: {len(ds)} runs, est {est:.1f} A100-h (at {EFFECTIVE_FLOPS/1e12:.0f} TFLOP/s)")
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phases", nargs="+")
    ap.add_argument("--out", default="slurm/configs/s3")
    ap.add_argument("--from", dest="from_results", default=None, help="collected parquet for follow-up phases")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    for ph in a.phases:
        write(ph, phase_configs(ph, a), a.out)


if __name__ == "__main__":
    main()
