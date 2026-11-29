---
title: "Suite 3 recipe: every ingredient of the CompleteP experiments"
---

*Living record. It says exactly how each Suite 3 experiment is run, so we can recall it, describe it in the blog, and rerun it. Update it whenever a setting changes or a phase runs (run log at the end). The reasoning behind each choice is in `notes/suite03_completep.md`; this file only records what we do.*

## 1. Model
- Decoder-only pre-LN transformer: `h ← h + r·Attn(LN₁(h))`, `h ← h + r·MLP(LN₂(h))`, final LN, unembedding. Code: `hptp/models/prelN_gpt.py`.
- Untied embedding and unembedding; no position embedding; **ALiBi** (Press et al. slopes, causal).
- MLP width 4N, **ReLU²**; biases in every hidden Linear; LayerNorm with gain and bias; no unembedding bias.
- Fixed head dim (64 in the Fig. 2 ladder and Ladder A, 32 in Ladder B); heads = N/d_head; attention logits `q·k / d_head` in every scheme.
- Vocabulary: GPT-2 BPE (50257 tokens), embedding table padded to 50304 rows; sequence length 2048.

## 2. Parameterizations (paper Table 1; single source of truth `hptp/param_tables.py`)
- `m_N = N/N_base`, `m_L = L/L_base`. Schemes: `sp`, `mup`, `alpha05` (α = 0.5), `completep` (α = 1). "SP/µP" in the depth ladders = `mup` at m_N = 1.
- Residual multiplier `m_L^-α` (α schemes), 1 otherwise. Unembedding forward × `1/m_N` (µP, α schemes), in training and evaluation.
- Init: embedding std σ; hidden weights std `σ/√m_N` (µP, α) or σ (SP); unembedding std σ; biases 0; LN gain 1, bias 0.
- AdamW LR multipliers: embedding 1; block LN `m_L^(α−1)`; hidden W `m_N^-1 m_L^(α−1)` (µP: `m_N^-1`; SP: 1); hidden bias `m_L^(α−1)`; final LN 1; unembedding 1.
- AdamW ε: everything inside blocks `ε m_N^-1 m_L^-α`; embedding, unembedding, final LN `ε m_N^-1` (SP: ε everywhere).
- Weight decay (decoupled, PyTorch AdamW): hidden W `λ m_N` (SP: λ); embedding and unembedding λ; none on LN params or biases.
- Base values: N_base = 256, L_base = 2 (Ladder B: 64, 2, d_head 32); σ_base = 0.02; η_base = 2^-8; ε_base = 1e-16; β = (0.9, 0.95).

## 3. Optimization
- AdamW (fused on CUDA). LR schedule: linear warmup over min(10% of steps, 375M tokens), then linear decay to 0 (`hptp/flops.py`).
- Weight decay: λ_base = 1/(τ_EMA · η · n_steps) with τ_EMA = 0.1407, using each run's own η and step count (Fig. 3 ladders). Fig. 2 ladder: λ = 0.
- Gradient clipping (global norm): **none** for the Fig. 2 ladder; **1.0 for every scheme** in Ladders A and B (provisional until the pilot's clip comparison). Every run logs the pre-clip grad norm and the fraction of clipped steps.
- Gradient accumulation over micro-batches; loss divided by the number of micro-batches.

## 4. Precision and kernels
- fp32 stored weights, gradients and AdamW states; matmuls in bf16 via `torch.autocast` on CUDA; logits upcast to fp32 for the cross-entropy. Residual stream and LayerNorms stay fp32 (nanochat's recipe, except nanochat keeps those in bf16). TF32 allowed for fp32 matmuls. Triton FP fusion pinned on (`TRITON_DEFAULT_FP_FUSION=1`). CPU/MPS: fp32 throughout.
- Attention: PyTorch FlexAttention with ALiBi as a `score_mod`, compiled (inside `torch.compile` of the model during training; a separately compiled copy when called eagerly). CPU tests use SDPA with an explicit ALiBi bias.

## 5. Data
- **Main runs: FineWeb-Edu, pre-tokenized with GPT-2 by Karpathy's llm.c** (`karpathy/fineweb-edu-100B-gpt2-token-shards` on Hugging Face, ODC-BY; made by llm.c's `dev/data/fineweb.py` from FineWeb-Edu `sample-100BT` with `tiktoken.get_encoding("gpt2").encode_ordinary`, i.e. the same tokenizer as ours). Each file: a 1024-byte header (256 int32: magic 20240520, version 1, token count) followed by uint16 tokens; the end-of-text token (50256) comes *before* each document. Shards hold 100M tokens.
- **Files used:** the validation shard `edu_fineweb_val_000000.bin` plus 28 training shards spread evenly over #1-#998 (`python scripts/prepare_data.py llmc-files --n-train 28`: 1, 38, 75, …, 961, 998): 2.8B training tokens (the largest planned run reads 2.54B), 5.8 GB on disk, nothing else kept. Downloaded on a Della login node straight into `$HPTP_DATA` with `hf download karpathy/fineweb-edu-100B-gpt2-token-shards --repo-type dataset --local-dir $HPTP_DATA --include <each file>`.
- **Checks before use** (`python scripts/prepare_data.py llmc --out $HPTP_DATA --n-train 28`, which then writes `meta.json` with `header_bytes: 1024`): header magic/version, header token count = file size, all token ids < 50257, end-of-text rate, and three whole documents per file decoded with our GPT-2 tokenizer and re-encoded to exactly the same tokens.
- **Validation split:** the first 20M tokens of the validation shard (9765 windows), fixed for all runs; periodic evals use its first 1M tokens.
- Training sequences: non-overlapping windows of 2049 tokens that never cross a shard boundary; visiting order = a PCG64 permutation of all windows seeded by the run seed; each window used at most once per run (the code stops if a run would need more).
- *Superseded 2026-11-28:* downloading FineWeb-Edu `sample/10BT` parquet files and tokenizing them ourselves (`scripts/prepare_data.py fineweb`, `slurm/prepare_data.slurm`, still in the repo).
- **Smoke test only:** TinyStoriesV2-GPT4 validation text, tokenized the same way (`scripts/prepare_data.py tinystories`, 300k validation tokens), sequences of 128-256 tokens.

## 6. Run sizing
- Tokens per parameter on P_total with the real vocabulary (V = 50257).
- Eq. 46 batch (sequences of 2048): `B = round_8(max(32, 0.7857 F^0.1527 − 306.8))`, with training FLOPs counted the paper's way, `F = tokens · (6 P_non-emb + 10 V N + 12 T N L)` (reconstructed from Table 5; reproduces all 25 of its batch sizes). Steps = ceil(tokens / (B · 2048)).
- Cost estimates and MFU use hardware FLOPs `6 P_non-emb + 6 V_pad N + 6 T N L` at an assumed 60 TFLOP/s per A100 (replaced by pilot measurements).

## 7. Experiments
| Phase | What | Settings |
|---|---|---|
| smoke, smoke_f2, smoke_cdepth, smoke_cwidth | pipeline check on one Della GPU (`slurm/smoke.slurm`) | N = 64, TinyStories; mini Fig. 3 ladder ± clip; mini Fig. 2 ladder (η 2^{-10,-8,-6,-4}, σ row 2^{-8,-4}); coordinate sweeps over L = 2..128 and N = 32..512 at η 2^-8 and 2^-5 |
| pilot, requeue, clip | throughput/memory per depth; forced requeue; clip vs no clip (Ladder A settings, L ∈ {16, 64}, η ∈ {2^-8, 2^-6}) | 200 steps / short |
| F2A0 | Fig. 2 coordinate gate | N = 256, L = 2..256, 3 schemes × 3 seeds, 10 steps, constant η = 2^-8, σ = 0.02, B = 128, λ = 0, no clip |
| **F2eta** | **Fig. 2 top row** | N = 256, L ∈ {2,4,8,16,32,64,128}, η = 2^-11..2^-4 (8), σ = 0.02, seed 0; 300M tokens = 1144 steps × 128 × 2048; warmup 114 steps; λ = 0; no clip; L = 2 run once (schemes identical) |
| F2seeds | error bars (**deferred**, 2026-11-28: single seed for now) | seeds 1, 2 at the 3 best η per (scheme, L) |
| **F2sigma** | **Fig. 2 bottom row** | N = 256, L ∈ {2,4,8,16,32,64,128}, σ = 2^-10..2^-2 (9; σ sets the init std of embedding, hidden W and unembedding at m_N = 1), η = 2^-8 (Table 4), seed 0; 300M tokens = 1144 steps × 128 × 2048; warmup 114 steps; λ = 0; no clip; L = 2 run once; 171 runs (9 + 3 × 6 × 9) |
| A0 | Ladder A coordinate gate | as F2A0 but Eq. 46 batch per L, λ from τ, clip 1.0 |
| **A1, A2, A3** | **Fig. 3** | N = 256, 20 TPP, Eq. 46 batch (B = 32/32/32/48/88/152/232 for L = 2..128), λ from τ, clip 1.0; A1: η = 2^-11..2^-5 at L ≤ 64, seed 0; A2 (**deferred**): seeds 1, 2 at the 3 best η; A3: L = 128 at 3-4 η |
| B0-B3 | Ladder B (fixed N/L = 32) | base (64, 2), d_head 32, SP/µP/CompleteP, rungs (64,2)..(512,16) |

Seeds: a seed fixes the init and the data order; every run in a sweep with the same seed shares both (paired comparisons across η and schemes). **All main sweeps use seed 0 only** (decision 2026-11-28); the extra-seed phases (F2seeds, A2) are deferred.

## 8. What every run records
- `results/<phase>/<run_id>.parquet`: full config, sizes, λ, final validation loss, final train loss, grad-norm stats, clipped fraction, spikes, throughput, MFU, git commit.
- `runs/<phase>/<run_id>/curves.parquet`: training loss, LR and grad norm every 20 steps; validation loss on the first 1M validation tokens at 10 evenly spaced steps (the last is the final step). The reported final `val_loss` is a separate evaluation on the full 20M-token split.
- `runs/<phase>/<run_id>/coords.parquet` and `coord_blocks.parquet`: coordinate statistics on a fixed probe (4 validation sequences × 256 tokens) after 0, 1, 2, 4, … updates and every 5% of training (residual-stream change, logits, per-block branch changes, attention logits, AdamW step size and ε regime per group).
- **Checkpoints:** one resume checkpoint per running job (full state, rewritten every 30 min, deleted when the run finishes). **No saved models** of any kind: a run is fully determined by its config, seed and git commit, so any model we want later is retrained (≤ 1.5 A100-h for a Fig. 2 run; GPU kernels make the copy equal up to normal numerical noise, not bit for bit).

## 9. Compute environment
- Local: MacBook (M3, MPS), Python venv `.venv-hptp`, PyTorch 2.15; unit tests only.
- Della: everything in `/scratch/gpfs/JWPILLOW/shaunak/hptp_primer/` (`repo/`, `venv/`, `raw/`, `data/`, `runs/`, `results/`, `smoke/`, `cache/`), with every cache redirected there by `slurm/della_env.sh`. Lab group scratch: 5 TiB cap, 480 GiB used on 2026-11-27; our footprint ~12 GB (venv 5.7 GB, data 5.8 GB) plus temporary resume checkpoints of running jobs (≤ ~20 GB at the busiest). Software (set up 2026-11-27): module `anaconda3/2026.7` → Python 3.14.6; venv with PyTorch 2.15.0+cu132 (CUDA 13.2), numpy, pandas, pyarrow, tiktoken, matplotlib, pytest, huggingface_hub, `pip install -e repo`; installed with `--no-cache-dir`; 82 unit tests pass on Della. Login node GPU: A100-PCIE-40GB, driver 615.71. venv size 5.7 GB.
- Jobs: one GPU per run; array jobs throttled (`slurm/submit_s3.sh`); logs in `logs_<tag>/`. Fig. 2 ladder: 1g.10gb MIG slices for L ≤ 32, whole A100-40GB cards (`nomig&gpu40`, class "full") for L = 64, 128 (`F2_HW`, §11). Ladders A and B still use the older rule (MIG / `gpu40` / full by estimated A100-hours) until they get measured tables like `F2_HW`. Della allows us 14 running MIG jobs at once; we throttle whole-A100 arrays at 8.

## 10. How to reproduce a phase (from `repo/` on Della)
```
source slurm/della_env.sh
python suites/s3_completep/make_configs.py F2eta            # -> slurm/configs/s3/F2eta_{mig,full}.jsonl
bash slurm/submit_s3.sh F2eta <tag>                          # one array per GPU class
python scripts/collect_results.py --raw $HPTP_RESULTS --out $HPTP_ROOT/collected F2eta
python suites/s3_completep/make_configs.py F2seeds --from $HPTP_ROOT/collected/F2eta.parquet
python suites/s3_completep/plot_fig3.py <collected parquet files> --out <png>   # --xvar sigma for the σ row
```

## 11. Decisions log
- 2026-11-24: paper-faithful architecture; FineWeb-Edu + GPT-2 tokenizer; one GPU per run; public repo; Della in manual mode.
- 2026-11-27: Fig. 2 before Fig. 3; 8-value η grid; σ row after review; paired seeds; Eq. 46 with the paper's FLOP count; coordinate checks with each ladder's own settings plus in-run logging; full 20M-token validation; precision as in §4; FlexAttention; clipping as in §3; dual code audit with all findings fixed (`.audit/20261127-2002/REPORT.md`); smoke test on Della; Della folder `shaunak/hptp_primer`; no saved models.
- 2026-11-28: η* (and σ*) = the best grid point with the lowest seed-averaged loss, no parabola fit; intervals by bootstrapping over seeds.
- 2026-11-28 (after the second dual audit, `.audit/20261128-0129/REPORT.md`): (1) a run counts as diverged only when its loss becomes non-finite; finite-but-large losses train to the end and report their real validation loss (the old extra cap of 1.5 ln V would have stopped every σ = 2^-2 run at step 0). (2) **Single seed (0) for all main sweeps**, paired across η and schemes; η* = the grid point with the lowest loss, no error bars for now. This matches the paper, which reports no seeds or error bars for Fig. 2/3, and its public code (EleutherAI/nanoGPT-mup, branch `completep`), which uses one fixed seed per run; only its coordinate checks use 3 seeds, as ours do. The bootstrap in `plot_fig3.py` resamples seeds independently per η (audit item 2) and must be made paired before any multi-seed analysis. (3) No paper-exact Fig. 7 phase: the per-ladder coordinate gates (F2A0, A0, B0) and the smoke test cover the Fig. 7 behavior.
- 2026-11-28: FineWeb-Edu from llm.c's GPT-2 token shards (28 train shards + validation, 5.8 GB) instead of downloading and tokenizing parquet files.
- 2026-11-28: Fig. 2 hardware per depth from measured speeds (`F2_HW` in make_configs.py): L≤32 on MIG 1g.10gb slices at micro-batch 4; L=64 (micro 8, for memory headroom) and L=128 (micro 8, no gradient checkpointing) on whole A100-40GB cards (`nomig&gpu40`), never 3g.40gb slices. GPU memory peaks ≤ 63% of the card (≤ 5.4 of 9.5 GB on MIG); `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Time limits = 3× expected training time + 1 h (`tlim_h` note; Della gpu-short QOS allows 24 h); a run that still hits its limit checkpoints and requeues.

## 12. Run log
| Date | Phase | Git commit | Slurm job IDs | GPU | Status / notes |
|---|---|---|---|---|---|
| 2026-11-27 | smoke (smoke, smoke_f2, smoke_cdepth, smoke_cwidth) on TinyStories | 78ffa93 (e533834 pulled while running; data-loader change does not affect TinyStories) | 18512630 | 1× A100-PCIE-40GB, della-l01g5 | COMPLETED in 28:20, 258/258 runs ok, 0 diverged, no errors. Depth coordinate check matches Fig. 7 (SP/µP grows, α=0.5 and CompleteP flat at η=2^-8); per-block Desideratum-2 rows collapse for α∈{0.5,1}; laziness ratio flat for CompleteP, ∝ L^-0.7 for α=0.5 (Fig. 6); width check: SP blows up, µP/CompleteP flat. Figures: results/smoke_della/figs. Warnings only: Triton FP-fusion default notice (now pinned), torch.jit.script on Python 3.14. |
| 2026-11-28 | pilot (200 steps, F2 settings, CompleteP, η=2^-8, L ∈ {2, 32} on MIG, {64, 128} on gpu40) | d09ad7f | 18514187 (MIG), 18514188 (gpu40) | MIG 1g.10gb; A100-40GB | submitted |
| 2026-11-28 | requeue test (L=16, Fig. 3 settings, 12-min limit, forced requeues) | d09ad7f | 18514191 | full A100-40GB | FAILED as a test: USR1 reached run.slurm but never the training loop; job cancelled at the time limit (resume checkpoint from the 2-min periodic save left in runs/). Fixed in 6c0f9ab (stop file). |
| 2026-11-28 | pilot results (partial) | d09ad7f | 18514187, 18514188 | | L=2 MIG: 131k tok/s (6.7 min); L=64 gpu40: 45.6k tok/s, MFU 8.5% (19.2 min), loss 10.9→5.3 in 200 steps; L=32 MIG and L=128 gpu40 still running |
| 2026-11-28 | requeue test v2 (stop-file path; resumes the v1 checkpoint) | 6c0f9ab | 18515401 | full A100-40GB | submitted |
| 2026-11-28 | F2A0 coordinate gate (72 runs) | 6c0f9ab | 18515402 | A100-40GB (gpu40) | submitted |
| 2026-11-28 | mbprobe (60 steps, F2 settings; L=32 MIG micro 2/4/8; L=64, 128 gpu40 micro 4/8/16/32) | 494f8d9 | 18515520 (MIG), 18515521 (gpu40) | MIG; A100-40GB | submitted |
| 2026-11-28 | pilot L=32 (MIG) done; requeue v2 done | 6c0f9ab | 18514187_0; 18515401 | | L=32 MIG: 30.6k tok/s, 28.6 min, loss →5.26, so a full F2 run ≈ 2.7 h. Requeue v2 resumed the v1 checkpoint (step 2872) and finished before the limit: resume verified on Della, stop-file path NOT exercised. |
| 2026-11-28 | requeue2 (fresh run name; must hit the 12-min limit, tests the stop file) | a40ab37 | 18516190 | full A100-40GB | submitted overnight |
| 2026-11-28 | requeue2 result | a40ab37 | 18516190 | full A100-40GB | PASSED: hit the limit twice; each time run.slurm created the stop file, training checkpointed (steps 1058, 2121), Slurm requeued, and the run resumed on another node; finished at step 3000, val loss 4.017, loss continuous across restarts. |
| 2026-11-28 | F2A0 result | 6c0f9ab | 18515402 | A100-40GB (gpu40) | PASSED: 72/72 ok. Matches Fig. 7: SP/µP final-layer update grows ~60x from L=2 to 256; CompleteP flat; α=0.5 shrinks; logits flat for all. Desideratum 2 (L × per-block update) collapses for α∈{0.5,1}; laziness flat ≈0.3 for CompleteP, ∝ L^-0.7 for α=0.5. Figures: results/della_collected/figs/F2A0_coord*.png. |
| 2026-11-28 | pilot L=128 and mbprobe results | d09ad7f; 494f8d9 | 18514188_0; 18515520, 18515521 | | The "gpu40" class lands on either whole A100-40GB or 3g.40gb MIG slices; whole cards are 2-4x faster. Steady tok/s: L=64 whole micro 8/16 = 110k/121k (14.9/28.5 GB), 3g slice micro 4 = 54k; L=128 (grad ckpt) whole micro 8 = 27.6k (14.7 GB), 3g slice micro 4/16 = 14.5k/16.3k; L=32 1g.10gb micro 2/4 = 32.5k/34.3k. OOM (expected; the probe looks for the limit): L=32 micro 8 on 10 GB, L=64 and 128 micro 32 on 40 GB. |
| 2026-11-28 | mbprobe2 (whole A100s; L=128 without grad ckpt micro 8/16; L=32 micro 16) | 8a262df | 18535564 | whole A100-40GB | L=128 micro 8 no ckpt: 57.0k tok/s, 24.8 GB (2.1x faster than with ckpt; ~7 min compile per start); micro 16 no ckpt: OOM. L=32 micro 16: 224k tok/s, 19.1 GB (kept on MIG: same GPU-hours, whole cards are scarcer). |
| 2026-11-28 | **F2eta** (Fig. 2 top row: N=256, L ∈ {2..128}, 3 schemes, η = 2^-11..2^-4, seed 0, 300M tokens, λ=0, no clip, diverged = non-finite loss only; 152 runs) | 2e5c62d | 18539581 (MIG, 104 runs; Della caps us at 14 running; 8:20 limit), 18539582 (whole A100-40GB, 48 runs, ≤8 at once, 5:32 limit) | MIG 1g.10gb (L≤32, micro 4); whole A100-40GB (L=64, 128, micro 8, no grad ckpt) | submitted; first runs start at loss 10.84 ≈ ln V |
| 2026-11-29 | **F2eta result** | 2e5c62d | 18539581, 18539582 | as above | COMPLETED: 152/152 runs exit 0, 0 diverged, all val losses finite. Run times: L=2-16 MIG 0.6-1.6 h, L=32 MIG 2.5 h, L=64 whole 0.8 h, L=128 whole 1.5 h. Matches Fig. 2 top row: η* (log2, L = 2..128) SP/µP −7,−7,−7,−8,−8,−8,−9, α=0.5 −7,−7,−6,−6,−6,−6,−5, CompleteP −7,−8,−7,−7,−8,−8,−8 (the −7/−8 zigzag is between near-tied neighbours). Best loss vs depth: CompleteP 4.36→3.74 (keeps improving), α=0.5 4.36→3.80, SP/µP best at L=32 (3.96) then worse (4.12 at L=128). At L=2's η* (2^-7), L=128 loses 4.72 (SP/µP), 4.05 (α=0.5), 3.80 (CompleteP). **Single seed: see §13.** Figure: results/della_collected/figs/F2eta_fig2_top.png; data: results/della_collected/F2eta.parquet. |
| 2026-11-29 | **F2sigma** (Fig. 2 bottom row: σ = 2^-10..2^-2 (9) at η = 2^-8, else as F2eta; 171 runs) | c512c25 (training code as 2e5c62d) | 18579321 (MIG, 117 runs, 8:20 limit), 18579322 (whole A100-40GB, 54 runs, 5:32 limit) | as F2eta | submitted. Pre-flight on the real configs: all parse, ids unique; init std = σ exactly for emb, hidden W and unemb in all 3 schemes; identical initial weights across schemes at each (L, σ); starting loss matches the exact random-logit value (18.3 at σ = 2^-2; the ln V + s²/2 shortcut overestimates it as 18.8); 88 tests pass; σ plot dry-run on dummy data works. |
| 2026-11-29 | **F2sigma result** | c512c25 | 18579321, 18579322 | as above | COMPLETED: 171/171 runs exit 0, 0 diverged, all val losses finite. Run times: L=2-32 MIG 0.6-2.6 h, L=64/128 whole A100. Matches Fig. 2 bottom row: σ* (log2, L = 2..128) SP/µP −6,−6,−6,−6,−5,−5,−4 (drifts up; deep curves jagged at small σ, e.g. L=128 at σ=2^-6 gives 5.21), α=0.5 −6,−6,−7,−7,−7,−7,−8 (drifts down; loss worse past L=16-32, partly because η=2^-8 is below α=0.5's own η* at depth), CompleteP −6 at every depth (L=8 shows −5 by 0.001 nats, a tie). At L=2's σ* (2^-6), CompleteP loss falls 4.38→3.76 with depth; SP/µP reaches 5.21 at L=128. **Single seed: see §13.** Figure: results/della_collected/figs/F2sigma_fig2_bottom.png; data: results/della_collected/F2sigma.parquet. |

## 13. Limitations and later work
- **One seed per point (F2eta and all main sweeps).** Every (scheme, L, η) point is a single run with seed 0, so there are no error bars and η* is the single lowest grid point. Neighbouring η values that differ by less than about 0.01 nats should be read as ties (e.g. CompleteP's −7/−8 zigzag in F2eta); conclusions rest only on shifts of a full grid step with a clear bowl on both sides. The high-η edge of the curves (2^-5, 2^-4) is visibly noisy. **Later:** average over more seeds (the deferred F2seeds / A2 phases: seeds 1, 2 at the best η per cell), after making the bootstrap in `plot_fig3.py` paired across η (audit 2026-11-28 item 2).
