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
- Weight decay: λ_base = 1/(τ_EMA · η · n_steps), using each run's own peak η and step count (Fig. 3 ladders). τ_EMA is tuned on our data at the base model (phase AT0, §7a), then held fixed and written explicitly into every Ladder A config (the code refuses a Ladder A config without it; RunConfig's own default is 0.1407). Fig. 2 ladder: λ = 0.
- Gradient clipping (global norm): **none** for the Fig. 2 ladder; **1.0 for every scheme** in Ladders A and B (decided 2026-11-29 without a separate clip test; matches the authors' code). Every run logs the pre-clip grad norm and the fraction of clipped steps.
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
| AT0 | τ_EMA tuning at the base (Ladder A, L = 2) | τ ∈ 0.01 × 10^{k/4}, k = 0..7 (0.01 .. 0.562), plus λ = 0 (9) × η = 2^-11..2^-4 (8); 72 runs; full detail §7a |
| AT1 | does τ_EMA transfer with depth? | τ ∈ {0.056, 0.1, 0.178, 0.316, 0.562} (5 quarter-decade steps centred on τ* = 0.178) × 3 schemes × L ∈ {16, 32}, at η*(L_base) = 2^-7 from AT0; 30 runs (§7a) |
| A0 | Ladder A coordinate gate | as F2A0 but Eq. 46 batch per L, λ from τ = 0.1 at η = 2^-8 (full-run steps), clip 1.0 (§7a) |
| **A1, A1x, A3, A3x** | **Fig. 3** | N = 256, 20 TPP, Eq. 46 batch (B = 32/32/32/48/88/152/232 for L = 2..128), λ from τ* = 0.178 (AT0, 2026-11-30), clip 1.0, seed 0. A1: fixed 8-point η grid 2^-11..2^-4 at L ≤ 64; A3: L = 128 at 4 η per scheme on the A1 results (12 runs, §7a.6); A1x/A3x: grid-edge extensions (§7a) |
| A2 | extra seeds (**deferred**, 2026-11-29) | seeds 1, 2 at the 3 best η per (scheme, L) |
| B0-B3 | Ladder B (fixed N/L = 32) | base (64, 2), d_head 32, SP/µP/CompleteP, rungs (64,2)..(512,16) |

Seeds: a seed fixes the init and the data order; every run in a sweep with the same seed shares both (paired comparisons across η and schemes). **All main sweeps use seed 0 only** (decision 2026-11-28); the extra-seed phases (F2seeds, A2) are deferred.

## 7a. Fig. 3 recipe (Ladder A), agreed 2026-11-29

Reasoning: `notes/suite03_ladderA_primer.md` (batch size, steps, τ_EMA) and `notes/suite03_completep.md` §6.2-6.3. Status: agreed 2026-11-29; the code changes listed at the end were made the same day; AT0, A0, A1 and AT1 have run (§12).

**Fixed for every Ladder A run**
- Model §1: N = 256, d_head = 64 (4 heads), L ∈ {2, 4, 8, 16, 32, 64, 128}, N_base = 256, L_base = 2. Schemes: `mup` ("SP/µP"), `alpha05`, `completep`. At L = 2 they are the same network, so L = 2 is trained once (scheme label `mup`, note `shared_base`).
- σ_init = 0.02 (the paper's σ_base, Table 4). F2sigma's L = 2 optimum is 2^-6 ≈ 0.016, with 0.02 between 2^-6 and 2^-5 on the flat bottom.
- AdamW: β = (0.9, 0.95), ε_base = 1e-16, per-group multipliers as in §2. Clip global norm at 1.0. Seed 0 (same init and data order everywhere).
- Tokens: 20 × P_total (V = 50257). Batch: Eq. 46 with the paper's FLOP count. Steps = ceil(tokens / (B · 2048)). Warmup = 10% of steps (the 375M-token cap never binds). Then linear decay to 0.

| L | P_total | tokens | B | steps | warmup | GPU | micro (accum) | train h (est.) |
|---|---|---|---|---|---|---|---|---|
| 2 | 27.3M | 0.546B | 32 | 8335 | 834 | MIG 1g.10gb | 4 (8) | 1.05 |
| 4 | 28.9M | 0.578B | 32 | 8817 | 882 | MIG | 4 (8) | 1.43 |
| 8 | 32.1M | 0.641B | 32 | 9781 | 978 | MIG | 4 (8) | 2.14 |
| 16 | 38.4M | 0.767B | 48 | 7807 | 781 | MIG | 4 (12) | 3.9 |
| 32 | 51.0M | 1.020B | 88 | 5661 | 566 | whole A100-40GB | 11 (8) | 1.3 |
| 64 | 76.3M | 1.526B | 152 | 4901 | 490 | whole A100 | 8 (19) | 3.9 |
| 128 | 126.8M | 2.537B | 232 | 5339 | 534 | whole A100, no grad ckpt | 8 (29) | 12.4 |

Speeds are the steady tokens/s measured in F2eta: L = 2/4/8/16/32 on MIG 145k/113k/83k/55k/33k; L = 64/128 whole 110k/57k. L = 32 on a whole A100 is from mbprobe2 (224k at micro 16; L = 32 is moved to whole cards because on MIG it would take 8.6 h). Time limit per run = 3 × estimated hours + 1 h, capped at Della's 24 h (L = 128 gets 24 h, with requeue covering any overrun).

**Weight decay.** λ_base = 1/(τ* · η · steps) for each run, so λ changes with depth (through steps) and along the η sweep. Fig. 3's x-axis moves η at fixed τ_EMA, as in the paper. Hidden W decay λ_base · m_N (= λ_base here); embedding and unembedding decay λ_base; LN and biases never decay. Example at τ = 0.1, η = 2^-8: λ = 0.307 / 0.290 / 0.262 / 0.328 / 0.452 / 0.522 / 0.479 for L = 2..128. Per-step decay ηλ = 1/(τ · steps) does not depend on η.

**Gradient noise scale (new logging, every Ladder A run).** McCandlish et al. 2018 App. A.1, with b = micro-batch and B = full batch:
- After the first micro-batch's backward, record s_b = ‖g_b‖² (times accum², undoing the loss scaling).
- After the last micro-batch, record s_B = ‖g_B‖² (the pre-clip global norm we already compute).
- Average both over each 20-step logging window. Then |G|² ≈ (B·s_B − b·s_b)/(B − b), tr Σ ≈ (s_b − s_B)/(1/b − 1/B), and B_simple = tr Σ / |G|² in sequences.
- Logged in `curves.parquet` (`noise_sb`, `noise_sB`, `noise_n` per row). The result row has `noise_G2_late`, `noise_trS_late`, `noise_Bsimple_late` (second half of training) and `noise_Bsimple_f10` .. `f100` (each tenth), all as ratios of step-weighted means. Needs accum ≥ 2 (true for every Ladder A size). Read-only: training is unchanged (tested).

**Phases, in order**
1. **AT0: tune τ_EMA at the base** (L = 2, shared base, MIG, 72 runs, ≈ 76 MIG-h, ≈ 6 h at %14). Kept (user, 2026-11-29): its τ* sets τ for A1 and the later phases. Exactly the L = 2 Fig. 3 run: 0.546B tokens, B = 32, 8335 steps, 834 warmup, clip 1.0, seed 0.
   - Grid (revised 2026-11-29): τ ∈ {0.01, 0.0178, 0.0316, 0.0562, 0.1, 0.178, 0.316, 0.562} (quarter decades) plus τ = None (λ = 0), crossed with η ∈ {2^-11, ..., 2^-4} (8 values, widened 2026-11-29).
   - **Selection** (`make_configs.select_tau_eta`). τ* = the τ whose best loss over η is lowest. τ values within 0.01 nats of it (our tie rule, §13) count as tied, and the tie goes to the one closest in log to 0.1. η*(L_base) = the best η at τ*.
   - Edge rule (phase AT0x): complete the 3 × 3 neighbourhood (one τ step, one η octave) of the best point; nothing is added when it is interior. A1 then reads AT0 + AT0x together.
   - If λ = 0 wins outright (by more than 0.01 nats), we stop and discuss.
   - We also report τ* separately for each η (Wang & Aitchison: it should not depend on η).
2. **A0: coordinate gate** (runs alongside AT0).
   - 72 ten-step runs: L ∈ {2..256} × 3 schemes × seeds {0, 1, 2}, constant η = 2^-8, Eq. 46 batch per L, λ from τ = 0.1 with the full run's step count, clip 1.0, any 40 GB GPU.
   - The exact τ doesn't matter over 10 steps (decay per step 1/(0.1 × 8335) ≈ 1.2e-3 at L = 2).
   - Pass criteria as in F2A0: CompleteP's final-layer update flat in L; SP/µP's growing; Desideratum 2 collapse for α ∈ {0.5, 1}.
3. **A1: the Fig. 3 η sweep** (after AT0 and A0 pass; 128 runs: 8 at L = 2, then 3 schemes × 5 depths × 8).
   - η ∈ {2^-11, ..., 2^-4} (fixed 8-point grid, the same as AT0's; user 2026-11-29, replacing the 7 points centred on η*(L_base)), **τ = τ* = 0.177828 for every run** (AT0 result, 2026-11-30), L ∈ {2, 4, 8, 16, 32, 64}.
   - The value is pinned in `make_configs.py` (`A_TAU_STAR`, with `A_ETA_STAR_BASE = 2^-7`). With `--from AT0.parquet` the selection is re-run and config writing stops if it disagrees; `--tau` alone overrides by hand.
   - λ = 1/(0.178 · η · steps): from 0.0092 (L = 64, η = 2^-4) to 2.35 (L = 2, η = 2^-11). Per-step decay ηλ = 1/(0.178 · steps) = 6.7e-4 at L = 2 and 1.1e-3 at L = 64.
   - The L = 2 row repeats AT0's 8 τ* configs exactly. That's deliberate: it measures run-to-run GPU noise on identical configs.
   - MIG ≈ 187 MIG-h; whole ≈ 123 A100-h.
4. **AT1: does τ transfer?** (submitted right after A1, at lower priority; 30 runs, ≈ 59 MIG-h + 19 A100-h).
   - 5 τ values centred on τ* (τ* × 10^{-2/4..2/4} = 0.056, 0.1, 0.178, 0.316, 0.562) × 3 schemes × L ∈ {16, 32}, all at η*(L_base) = 2^-7. L = 16 on MIG (15 runs), L = 32 on whole A100s (15 runs).
   - The τ = 0.178 runs repeat A1's η = 2^-7 runs at L = 16 and 32 (6 configs, identical apart from the phase name): a second noise-floor check.
   - Read-out: τ*(scheme, L) against τ*(L = 2). A drift is reported as a finding, and nothing is re-tuned. For α = 0.5, the hidden weights' effective timescale is τ · (L/2)^{1/2} (primer §2.4).
5. **A1x: grid edges.** If a (scheme, L) cell's best η is at the grid edge, add the next octave beyond it (`select_followups.py`).
6. **A3: L = 128** (after A1 at L ≤ 64 is complete; on the A1 results 12 runs × 12.8 h ≈ 153 A100-h; one wave at throttle 12).
   - Per scheme: η*(L_base) (the panel-4 point) plus a bracket around the η* extrapolated to L = 128 (`select_followups.a3_etas`; rule agreed 2026-12-01 after the code audit):
     - p = log2 η* at L = 128 from a straight-line fit of the grid η*(L) (log2) vs log2 L over L ∈ {8, 16, 32, 64}. If p is a whole number plus one half (the line passes exactly between two grid points, as CompleteP's −7, −7, −8, −7 does at −7.5), take the four nearest grid points (−9, −8, −7, −6). Otherwise r = the nearest whole number and {r−1, r, r+1}.
     - The same line through each depth's parabola vertex (the best grid point and its two neighbours; a sub-grid estimate of η*) gives p_v. The grid point nearest p_v gets a neighbour on each side. This runs A3x's most likely extra point up front: on the A1 results p_v ≈ −7.65 for SP/µP and −7.70 for CompleteP, so 2^-9 is added for both.
     - Overlaps are merged. τ = τ*. On the A1 results: SP/µP and CompleteP 2^-9..2^-6, α = 0.5 2^-7..2^-4.
   - `preflight_ladderA.py A3 --a1 <A1.parquet>` recomputes the η set with its own code (exact fractions for the straight line) and refuses configs that differ.
7. **A3x:** for each scheme, add any missing octave neighbour of its best L = 128 point (+12.8 h).
8. **Readouts:**
   - AT0 heat map (loss vs τ and η);
   - AT1 loss-vs-τ curves;
   - Fig. 3 four panels plus η* vs L (`plot_fig3.py` on A1, A1x, A3, A3x);
   - critical-batch estimate vs L (from B_simple per tenth, `hptp.train.noise_bcrit`), with Eq. 46's B marked, and B_simple vs training progress per L;
   - fraction of clipped steps vs L.

**Throttles and timing.**
- MIG arrays %14 (Della's cap for us); whole-A100 arrays %12 (raised from 8, 2026-11-29). Defaults in `submit_s3.sh`, overridable with THR_MIG / THR_GPU40 / THR_FULL.
- Della may hold tasks pending if its own per-user limits are lower; nothing fails.
- Arrays submitted earlier get priority, so A1 goes before AT1.
- Rough timeline, ignoring queue waits:
  - AT0 + A0: about 0-6 h.
  - A1 + AT1: about 6-24 h. The whole-A100 part finishes around 18 h, the MIG part around 24 h.
  - A3: one wave of about 12.5 h, finishing around 36-38 h.
- Total GPU time ≈ 330 MIG-h + ≈ 300 A100-h.
- Peak scratch use ≈ 12 GB plus ≤ ~30 GB of resume checkpoints while 12 L = 128 runs are going.

**Approvals.** Every Della step needs your separate yes:
1. push the code to GitHub and pull it on Della;
2. submit AT0 + A0;
3. after we look at AT0: submit A1 and AT1;
4. submit A3 (and any A1x/A3x).

**Code changes before AT0** (done 2026-11-29: 96 tests pass; local MPS dry run of real AT0 and A1 configs; `scripts/preflight_ladderA.py` passes on AT0, A0, A1, AT1, A3):
1. `hptp/train.py`: noise-scale logging, as above.
2. `make_configs.py`:
   - an `A_HW` table (table above) with time limits;
   - phases AT0 and AT1, with τ in the run id;
   - A1 taking τ* (and AT1 taking τ* and η*(L_base)) from the collected AT0 parquet (`--from`), with `--tau` / `--eta-center` as a manual override (since 2026-11-30: pinned as `A_TAU_STAR` / `A_ETA_STAR_BASE`, and `--from` must reproduce them);
   - every Ladder A config carrying τ* explicitly (the RunConfig default is 0.1407).
3. `select_followups.py`: A1x/A3 read A1's actual η grid and τ* from the results instead of the old fixed `ETA_GRID` (2^-11..2^-5).
4. `slurm/submit_s3.sh`: whole-A100 throttle 12.
5. Plots (`suites/s3_completep/plot_tau.py at0 | at1 | noise`): AT0 heat map, AT1 curves, B_simple and clipping vs depth.
6. Pre-flight script for the real Ladder A configs. It checks:
   - parse and unique ids;
   - B, steps, warmup and tokens against the table;
   - λ = 1/(τηS) per run;
   - micro divides B;
   - hardware class and time limit;
   - init stds;
   - identical initial weights across schemes at each L.

## 8. What every run records
- `results/<phase>/<run_id>.parquet`: full config, sizes, λ, final validation loss, final train loss, grad-norm stats, clipped fraction, spikes, throughput, MFU, git commit.
- `runs/<phase>/<run_id>/curves.parquet`: training loss, LR and grad norm every 20 steps; validation loss on the first 1M validation tokens at 9 evenly spaced steps (each tenth of training; the tenth mark is the last step, where only the final evaluation runs). The reported final `val_loss` is that final evaluation on the full 20M-token split (corrected after the 2026-11-29 audit).
- `runs/<phase>/<run_id>/coords.parquet` and `coord_blocks.parquet`: coordinate statistics on a fixed probe (4 validation sequences × 256 tokens) after 0, 1, 2, 4, … updates and every 5% of training (residual-stream change, logits, per-block branch changes, attention logits, AdamW step size and ε regime per group).
- Ladder A onward: first-micro-batch and full-batch squared gradient norms per logging window, and the gradient noise scale B_simple derived from them (§7a).
- **Checkpoints:** one resume checkpoint per running job (full state, rewritten every 30 min, deleted when the run finishes). **No saved models** of any kind: a run is fully determined by its config, seed and git commit, so any model we want later is retrained (≤ 1.5 A100-h for a Fig. 2 run; GPU kernels make the copy equal up to normal numerical noise, not bit for bit).

## 9. Compute environment
- Local: MacBook (M3, MPS), Python venv `.venv-hptp`, PyTorch 2.15; unit tests only.
- Della: everything in `/scratch/gpfs/JWPILLOW/shaunak/hptp_primer/` (`repo/`, `venv/`, `raw/`, `data/`, `runs/`, `results/`, `smoke/`, `cache/`), with every cache redirected there by `slurm/della_env.sh`. Lab group scratch: 5 TiB cap, 480 GiB used on 2026-11-27; our footprint ~12 GB (venv 5.7 GB, data 5.8 GB) plus temporary resume checkpoints of running jobs (≤ ~20 GB at the busiest). Software (set up 2026-11-27): module `anaconda3/2026.7` → Python 3.14.6; venv with PyTorch 2.15.0+cu132 (CUDA 13.2), numpy, pandas, pyarrow, tiktoken, matplotlib, pytest, huggingface_hub, `pip install -e repo`; installed with `--no-cache-dir`; 82 unit tests pass on Della. Login node GPU: A100-PCIE-40GB, driver 615.71. venv size 5.7 GB.
- Jobs: one GPU per run; array jobs throttled (`slurm/submit_s3.sh`); logs in `logs_<tag>/`. Fig. 2 ladder: 1g.10gb MIG slices for L ≤ 32, whole A100-40GB cards (`nomig&gpu40`, class "full") for L = 64, 128 (`F2_HW`, §11). Ladder A: L ≤ 16 on MIG, L ≥ 32 on whole A100s (`A_HW`, §7a). Ladder B still uses the older rule (MIG / `gpu40` / full by estimated A100-hours). Della allows us 14 running MIG jobs at once; we throttle whole-A100 arrays at 12 (8 through F2).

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

- 2026-11-29: Fig. 3 (Ladder A) recipe, §7a. The decisions:
  - τ_EMA is tuned at the base model (AT0), its transfer is tested at L ∈ {16, 32} (AT1), and it is not re-tuned per scheme;
  - the A1 η grid is centred on AT0's η*(L_base) (superseded the same day: fixed grid 2^-11..2^-4, see §7a);
  - clip at 1.0 without a separate clip test;
  - seed 0 only (A2 deferred);
  - L = 128 at 3-4 η per scheme;
  - log the gradient noise scale;
  - whole-A100 throttle 12.

  Background: `notes/suite03_ladderA_primer.md`.
- 2026-12-01 (code audit `.audit/20261201-1035/REPORT.md`, single auditor; 14 of 15 spec items OK):
  - A3 bracket rule made explicit (§7a.6): a straight-line prediction exactly between two grid points takes the four nearest points, and the grid point nearest the parabola-vertex prediction gets a neighbour on each side (adds 2^-9 for SP/µP and CompleteP: 12 runs). Previously Python's `round()` decided, and CompleteP's bracket depended on floating-point error;
  - the pre-flight recomputes A3's η set from A1 independently;
  - the batch-check estimator is in code (`hptp.train.noise_bcrit`) and in the noise figure;
  - every Ladder A train config must carry τ explicitly, except the pre-tuning infrastructure tests (requeue, requeue2, clip); an exactly symmetric τ tie in AT0 goes to the lower loss.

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
| 2026-11-29 | **AT0** (τ tuning at L = 2: 8 τ (0.01..0.562, quarter decades) + λ = 0, × η = 2^-11..2^-4; 72 runs; Fig. 3 sizing: 0.546B tokens, B = 32, 8335 steps, clip 1.0) | 8775551 | 18644379 (MIG 1g.10gb, %14, 4:08 limit) | MIG | submitted. Pre-flight (strict, every field) on Della's own config file: passes; identical to the locally generated file; init 1.000σ per group, init loss 10.85. 143 tests pass; dual audit 2026-11-29 findings 1-7 fixed. |
| 2026-11-29 | **A0** (Ladder A coordinate gate: L = 2..256 × 3 schemes × seeds 0-2, 10 steps, η = 2^-8, Eq. 46 B, clip 1.0, λ from τ = 0.1 with full-run steps; 72 runs) | 8775551 | 18644420 (gpu40, %12, 1:30 limit) | A100 40GB | submitted. Pre-flight passes on Della's config file. |
| 2026-11-30 | **A0 result** | 8775551 | 18644420 | A100 40GB | PASSED: 72/72 exit 0 (L = 256 about 17 min each, L ≤ 32 under 1 min: 10 steps plus probes). Same picture as F2A0, with Eq. 46's B (32..352), clip 1.0 and λ from τ = 0.1: at step 10, SP/µP's ‖h_L^t − h_L^1‖ grows about 40x from L = 2 to 256, CompleteP's does not grow (it stays at 0.22-0.78 of its L = 2 value), α = 0.5's shrinks; logits change flat (2.8-3.9) for all. L × per-block update (Desideratum 2): SP/µP 1.0 → 303, α = 0.5 1.01 → 1.33, CompleteP 1.01 → 0.70 (F2A0: 1.02 → 0.70). Laziness: CompleteP flat ≈ 0.3, α = 0.5 falls to 0.022 at L = 256, SP/µP rises to 0.84. Non-finite values are only the by-design ones (‖h^0 − h^1‖ at t = 0; train loss and grad norm at t = 10). Figures: results/della_collected/figs/A0_coord*.png. |
| 2026-11-30 | **AT0 result** | 8775551 | 18644379 | MIG 1g.10gb | COMPLETED: 72/72 exit 0, 63-68 min each, 0 diverged, no requeues. **τ* = 0.178, η*(L_base) = 2^-7** (selection rule: best 4.0833 at τ = 0.316, η = 2^-7; τ ∈ {0.178, 0.316, 0.562} tie within 0.01 nats and the tie goes to the one closest to 0.1; τ = 0.1 is 0.0103 behind). Interior on both axes, so no AT0x. Flat optimum: τ from 0.18 to 0.56 within 0.01 nats and 0.1 just outside, consistent with the paper's 0.14 and Power Lines' ≈ 0.2. No weight decay: best 4.097 at 2^-7, 0.014 nats behind, so decay helps a little and the plan continues. Short τ (0.01-0.03) hurts a lot (up to +0.21 at the best η). Best η is 2^-7 for every τ ≥ 0.056 except τ = 0.1, where 2^-6 wins by 0.0001; 2^-6 is within 0.0035 of 2^-7 for all of them; per η, the best τ drifts from 0.32 at small η to 0.1 at 2^-4 (Wang & Aitchison's η-independence holds only roughly). Clipping: for τ ≥ 0.1, about 0.5-1% of steps near the optimum (0.5% at 2^-6, 0.65% at 2^-7, about 1% at 2^-8); with strong decay much more (17-97% at 2^-8 for τ ≤ 0.056, 90-99% at small η). Noise scale B_simple (second half) at the optimum ≈ 22 sequences vs Eq. 46's B = 32, but it depends strongly on η (5-30 across the η grid at τ*), so this only says L = 2's batch is in the right range. Figure: results/della_collected/figs/AT0_tau.png; data: results/della_collected/AT0.parquet. |
| 2026-11-30 | **A1** (Fig. 3 η sweep: τ = 0.177828 pinned from AT0, η = 2^-11..2^-4, L ∈ {2..64}, 3 schemes, L = 2 once; 128 runs; Eq. 46 batch 32/32/32/48/88/152; clip 1.0; seed 0). Pre-flight: configs written on Della from AT0.parquet are byte-identical to local ones; `preflight_ladderA.py A1 AT1 --tau 0.177828 --eta-center 0.0078125 --init` passed (all fields, run sets, λ, hardware, init at every L); no jobs queued, no stale A1 folders | 029f940 | 18677929 (mig, 80 tasks %14, 12:37 limit), 18677930 (full, 48 tasks %12, 12:33 limit) | MIG 1g.10gb (L ≤ 16); whole A100-40GB (L = 32, 64) | submitted; logs in repo/logs_A1/ |
| 2026-11-30 | **AT1** (τ transfer: τ ∈ {0.0562, 0.1, 0.178, 0.316, 0.562} × 3 schemes × L ∈ {16, 32} at η = 2^-7; 30 runs; B = 48 / 88; clip 1.0; seed 0). Same pre-flight as A1. The six τ = 0.178 runs repeat A1's η = 2^-7 runs at L = 16, 32 | 029f940 | 18678003 (mig, 15 tasks %14, 12:37 limit), 18678004 (full, 15 tasks %12, 4:47 limit) | MIG 1g.10gb (L = 16); whole A100-40GB (L = 32) | submitted after A1 (A1 has priority); logs in repo/logs_AT1/ |
| 2026-12-01 | **A1 result** | 029f940 | 18677929, 18677930 | MIG 1g.10gb; whole A100-40GB | COMPLETED: 128/128 exit 0, 0 diverged, no requeues. Median run times: L = 2/4/8/16 MIG 1.1/1.4/2.1/3.8 h; L = 32/64 whole A100 1.3/3.9 h. **η* (log2, L = 2..64):** SP/µP −7 at every depth; α = 0.5 −7, −6, −6, −6, −6, −5 (drifts right, as in F2eta); CompleteP −7, −7, −7, −7, −8 (beats −7 by 0.0003, a tie), −7. No best point on a grid edge, so **no A1x** (generator writes 0 runs). SP/µP's optimum does not move but its high-η side steepens: 4× above η* costs 0.013 nats at L = 2, 0.21 at L = 64 (CompleteP 0.073). Panel 4 (η = 2^-7), SP/µP − CompleteP: −0.002, 0.006, 0.007, 0.012, **0.029** nats at L = 4..64; α = 0.5 − CompleteP: 0.003, 0.015, 0.030, 0.062 at L = 8..64 (α = 0.5's η* has moved off 2^-7). Best over η at L = 64: CompleteP 3.306, α = 0.5 3.314, SP/µP 3.335. Clipping at η = 2^-7: ≈ 1% of steps, α = 0.5 4% at L = 64. **Noise floor** (GPU nondeterminism, identical configs): A1's L = 2 row repeats AT0's τ* row (differences ≤ 0.001 nats for η ≤ 2^-5, 0.0065 at 2^-4), and AT1's six τ = 0.178 runs repeat A1 runs at L = 16, 32 (≤ 0.004). So gaps below about 0.004 nats near η* are noise, more at the high-η edge (a lower bound; seeds add more). **Batch check** (CompleteP, η = 2^-7; `hptp.train.noise_bcrit`: each tenth's B_simple weighted by that tenth's share of the minimum step count, i.e. McCandlish's B_crit = E_min/S_min with B_simple standing in for B_noise): 15, 21, 28, 43, 54, 69 vs Eq. 46's 32, 32, 32, 48, 88, 152. Eq. 46 is about 2× higher at L = 2-4 (where B sits at its floor of 32), close at L = 8-16, and 1.6-2.2× higher at L = 32-64; fit ∝ F^0.53 (all) or F^0.38 (L ≥ 8), extrapolating to ≈ 110-150 at L = 128 vs Eq. 46's 232. A rough estimate, not a measurement: single seed, one η (B_simple changes several-fold with η), 1.2 decades of F, depth only, and the last tenth alone moves each value by about 25%. **L = 32 is less reliable:** in 13 of the 39 L = 32 runs (A1 and AT1) the late-training ratio s_b/s_B exceeds B/b = 8, which it cannot do in expectation, so those windows give no estimate (here tenth 9 is dropped); cause not yet known (§13). Kept Eq. 46 for A3 (same batch for every scheme at a depth, so the η comparison is unaffected). Figures: results/della_collected/figs/fig3_A1.png, A1_noise.png; data: results/della_collected/A1.parquet. |
| 2026-12-01 | **AT1 result** | 029f940 | 18678003, 18678004 | as above | COMPLETED: 30/30 exit 0, 0 diverged. **τ transfers within resolution:** best τ at L = 16 and 32 is 0.316 for SP/µP and CompleteP, 0.178 for α = 0.5; the pinned 0.178 costs ≤ 0.004 nats (within the noise floor), and L = 2 had 0.178 and 0.316 tied. The small-τ (strong decay) side steepens with depth: CompleteP τ = 0.056 costs 0.031 nats at L = 2, 0.062 at L = 32, so deep models may prefer slightly weaker decay; not enough to change A3. α = 0.5's small-τ side is much flatter (τ = 0.056 costs 0.017 nats at L = 16 and 0.014 at L = 32, against about 0.05-0.06 for the other two), the direction primer §2.4 predicts (its hidden weights' effective timescale grows as τ · (L/2)^{1/2}); its different best τ (0.178) is within noise. Figure: results/della_collected/figs/AT1_tau.png; data: results/della_collected/AT1.parquet. |
| 2026-12-02 | **A3** (L = 128: 12 runs, τ = 0.177828 pinned, bracket rule of §7a.6 agreed 2026-12-01 after the code audit `.audit/20261201-1035/REPORT.md`; N = 256, P_total 126.8M, 2.537B tokens, Eq. 46 B = 232, 5339 steps, 534 warmup, micro 8 × 29 accum, no grad ckpt, clip 1.0, seed 0). η (log2): SP/µP −9..−6 (line −7.000, vertex line −7.646); CompleteP −9..−6 (line −7.500, vertex line −7.696); α = 0.5 −7..−4 (line −5.000, vertex line −4.936). λ = 1/(τ η steps) from 0.539 (2^-9) to 0.0169 (2^-4); ηλ = 1.05e-3 per step for every run. Pre-flight: no jobs queued, no A3 folders in runs/ or results/; Della pulled to 9089eba; configs written on Della from collected/A1.parquet are byte-identical to local ones (`A3_full.jsonl`, sha256 b2f8c16e…e49f36a, copy in results/della_configs/); `preflight_ladderA.py A3 --tau 0.177828 --eta-center 0.0078125 --a1 A1.parquet` passed (η sets recomputed independently, every field checked) | 9089eba | 18820330 (full, 12 tasks %12, 24:00 limit, `nomig&gpu40`, 4 CPU, 64 GB) | whole A100-40GB | submitted; est. 12.76 A100-h each, ≈ 153 A100-h, one wave of ≈ 13 h; logs in repo/logs_s3A3_v1/. L = 32 noise-scale check (§13) not run. |
| 2026-12-02 | **A3 result** | 9089eba | 18820330 | whole A100-40GB | COMPLETED: 12/12 exit 0, 0 diverged, no requeues, 12.1-12.4 h each (≈ 147 A100-h, under the 153 estimate). Collected with `della_do.sh collect A3`, copied to results/della_collected/A3.parquet. **Val loss at L = 128 (log2 η: loss):** SP/µP −9: 3.2220, −8: 3.2038, **−7: 3.2033**, −6: 3.2743; CompleteP −9: 3.2016, −8: 3.1504, **−7: 3.1418**, −6: 3.1893; α = 0.5 −7: 3.2525, −6: 3.1888, **−5: 3.1599**, −4: 3.1665. **η* (log2, L = 2..128):** CompleteP −7, −7, −7, −7, −8, −7, **−7**: flat to L = 128, so CompleteP transfers over a 64× depth range; SP/µP −7 everywhere, but −8 ties −7 at L = 128 (0.0004 nats) and its high-η side keeps steepening (one octave above η* costs 0.031 nats at L = 64, 0.071 at L = 128; CompleteP 0.042, 0.047); α = 0.5 stays at −5 (its drift to the right stops between 64 and 128 at this resolution). Every best point has both octave neighbours, so **no A3x** (`make_configs.py A3x` writes 0 runs). **Panel 4 (η = 2^-7), minus CompleteP:** SP/µP 0.029 → **0.062** nats from L = 64 to 128; α = 0.5 0.062 → 0.111. At each scheme's own best η: SP/µP +0.062, α = 0.5 +0.018. CompleteP's best loss 3.306 → 3.142 from L = 64 to 128. Clipping at η = 2^-7: CompleteP 0.75% of steps, SP/µP 1.3%, α = 0.5 4.9% (rising with depth). Critical-batch check (`noise_bcrit`, η = 2^-7): B_simple ≈ 82 for CompleteP and α = 0.5, 64 for SP/µP, against Eq. 46 B = 232; the ratio B/B_simple grows 1.6 → 2.2 → 2.8 (CompleteP, L = 32/64/128), so Eq. 46 sits further above the noise-scale estimate as depth grows (Eq. 46 kept, as decided). Figures: results/della_collected/figs/fig3_A1_A3.png, A1_A3_noise.png. L = 32 noise-scale check (§13) still not run. |
| 2026-12-02 | **Fig. 3 final** (analysis only) | | | | `plot_fig3.py A1.parquet A3.parquet --gap completep --out results/della_collected/figs/fig3_final.png`: the paper's four panels, η* vs L, and a new opt-in panel with loss minus CompleteP (at η*(L_base) and at each depth's own best), because panel 4's 0.03-0.11 nat gaps are invisible on a 1-nat axis. Checks before it: A3 results match their configs field by field; A1 and A3 share every setting and the training code (029f940 → 9089eba only adds `noise_bcrit`); η* table and gaps recomputed by hand. Blog: Fig. 3 section and batch-size paragraph drafted in blog/posts/completep (figures fig3_final.png, A1_A3_noise.png). |

## 13. Limitations and later work
- **Noise-scale anomaly at L = 32 (open).** In 13 of the 39 L = 32 runs of A1 and AT1, the late-training average of s_b (first micro-batch) is more than B/b = 8 times that of s_B (full batch), which cannot happen in expectation; those windows give no B_simple. The estimator is correct on CPU, including micro-batches of 11. L = 32 is the only depth with B = 88, so all its runs share one seed-0 batch sequence; one unusual sequence in a late first micro-batch would raise s_b about 64 times more than s_B. A GPU-side cause is not ruled out. Training and every loss-based result are unaffected. **Check (needs the user's yes for a read-only Della command, possibly from another session):** the per-window `noise_sb` / `noise_sB` curves of the L = 32 runs in `runs/A1/*/curves.parquet`; a few large spikes in s_b near the end support the outlier explanation, s_b high in every window points to the GPU path.
- **One seed per point (F2eta and all main sweeps).** Every (scheme, L, η) point is a single run with seed 0, so there are no error bars and η* is the single lowest grid point. Neighbouring η values that differ by less than about 0.01 nats should be read as ties (e.g. CompleteP's −7/−8 zigzag in F2eta); conclusions rest only on shifts of a full grid step with a clear bowl on both sides. The high-η edge of the curves (2^-5, 2^-4) is visibly noisy. **Later:** average over more seeds (the deferred F2seeds / A2 phases: seeds 1, 2 at the best η per cell), after making the bootstrap in `plot_fig3.py` paired across η (audit 2026-11-28 item 2).
