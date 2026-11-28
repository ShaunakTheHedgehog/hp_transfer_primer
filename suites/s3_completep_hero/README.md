# CompleteP hero ladder (exploratory)

A laptop-scale version of the depth-transfer results in Dey et al. 2025 (CompleteP, arXiv 2505.01618).
This is a quick look, not the audited Suite 3 code: one seed, one width, a short depth range.

Setup: pre-LN decoder, untied embeddings, ALiBi, ReLU² MLP (4N), d_head 16, byte-level vocab,
TinyStoriesV2-GPT4-valid (22.5 MB, last 1.5 MB held out). N = N_base = 64, L_base = 2,
AdamW (0.9, 0.95), wd 0, 10% linear warmup then linear decay to zero, batch 32 × 128 tokens.
Parameterizations follow Table 1 of the paper (see the docstring in `ladder.py`).
At N = N_base, SP and µP are the same model, so the depth ladder compares SP/µP with α = 0.5 and CompleteP.

| run | command | figure |
|---|---|---|
| LR sweep, 20 TPP, L ∈ {2,4,8,16} | `python ladder.py lr --workers 3` | `figs/lr_transfer_20tpp.png` (cf. Fig. 3) |
| init-std sweep, 20 TPP, η = 2^-8 | `python ladder.py init --lr 0.00390625 --workers 3` | `figs/init_transfer_20tpp.png` (cf. Fig. 2 bottom) |
| LR sweep, fixed 2M tokens, L ≤ 64 | `python ladder.py lr --tokens 2000000 --depths 2,4,8,16,32,64 --tag lr_fixedtok --workers 3` | `figs/lr_transfer_fixedtok.png` (cf. Fig. 2 top) |
| coordinate check, 10 steps, L ≤ 128 | `python ladder.py coord --params mup,alpha05,completep --depths 2,4,8,16,32,64,128 --lr 0.00390625 --sigma 0.06 --seeds 3 --tag coord2` | `figs/coord_check.png` (cf. Fig. 7, plus per-block rows for Fig. 6's point) |

## First results (1 seed, 2026-11-24)

- Base optimum η* ≈ 2^-8 at L = 2, the same η_base the paper reports.
- 20 TPP, L ≤ 16: both SP/µP and CompleteP keep η* within ~0.5 octave and σ* ≈ 2^-5. SP/µP has the narrower stable range at high LR.
- Fixed 2M tokens, L ≤ 64: SP/µP's best loss stops improving past L = 16 (1.20 → 1.23 at L = 64), its optimum drifts down, and the high-LR side collapses. CompleteP keeps improving (1.33 → 1.11) with a wider basin, but its fitted optimum drifts *up* by ~1.3 octaves (the L = 32, 64 curves are flat between 2^-7 and 2^-6).
- Coordinate check: SP/µP's residual stream grows ∝ L; α = 0.5 and CompleteP stay Θ(1). Per-block branch updates under α = 0.5 vanish with depth (lazy); under CompleteP they level off at Θ(1).

Results land in `results/completep_hero/<tag>.jsonl`; `python plot.py` rebuilds every figure.
Runs are claimed through files in `claims_<tag>/`, so a rerun with the same tag skips finished work.
On an 8 GB M3, 3 worker processes is the most that fits; a 20-TPP L=16 run takes about 17 min alone.
