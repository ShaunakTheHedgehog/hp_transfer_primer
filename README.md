# hp_transfer_primer

Replicating hyperparameter transfer results, from width-wise μP to CompletedP:
tune learning rates and initialization scales on a small model, then show they carry over
to a much larger one.

**Current focus: CompleteP** ([Dey et al. 2025](https://arxiv.org/abs/2505.01618)), which makes the best
learning rate of a pre-LN transformer stay put as depth grows. I reproduced its depth-transfer results
(Figs. 2 and 3) from scratch in PyTorch, performing hundreds of training runs of GPT-2 style transformer models from 2 to 128 layers on
FineWeb-Edu (~1000 GPU-hours on A100s and MIGs).

**Write-up:** [Tuning a 2-layer transformer, training a 128-layer one: replicating CompleteP](https://shaunakthehedgehog.github.io/hp_transfer_primer/posts/completep/)
derives each scaling rule and walks through the results.

## CompleteP results

Three ways to scale a residual block with depth $L$: SP/μP (no depth correction), $\alpha = 1/2$
(branch multiplier $L^{-1/2}$) and CompleteP ($\alpha = 1$, multiplier $L^{-1}$). Width is fixed at
$N = 256$; depth runs from 2 to 128 layers; every point is a full training run.

**Fig. 2, fixed 300M tokens.** CompleteP's best learning rate stays at $2^{-7}$ to $2^{-8}$ (a near-tie
between neighbouring grid points) from 2 to 128 layers, and its loss keeps improving with depth. The best
learning rate for $\alpha = 1/2$ drifts up with depth, and for SP/μP it drifts down; at the learning rate
tuned at 2 layers, SP/μP gets worse past 8 layers.

![LR transfer across depth at fixed tokens (cf. CompleteP Fig. 2, top)](results/della_collected/figs/F2eta_fig2_top.png)

**Fig. 3, 20 tokens per parameter** (tokens, batch size and weight decay all scale with model size).
CompleteP's best learning rate is $2^{-7}$ at every depth from 2 to 128 (one tie at 32 layers). SP/μP keeps
the same best learning rate here, but falls further behind CompleteP as depth grows (0.06 nats at 128
layers), and $\alpha = 1/2$ again drifts to larger learning rates.

![LR transfer across depth at 20 tokens per parameter (cf. CompleteP Fig. 3)](results/della_collected/figs/fig3_final.png)

Single seed throughout. Run logs, decisions and deviations from the paper are in
[`notes/suite03_recipe.md`](notes/suite03_recipe.md); the derivations are in
[`notes/suite03_completep.md`](notes/suite03_completep.md).

## Suites

Each suite goes: desiderata and derivations, a parameterization table, coordinate checks, transfer plots,
then a blog post.

| Suite | Topic | Main reference | Status |
|---|---|---|---|
| 0 | Pipeline check: MLP on CIFAR-10, SP vs μP | Yang et al. 2022 (Tensor Programs V) | teaching note drafted |
| 1 | Width μP (AdamW, SGD, Muon) | Tensor Programs V; Vyas et al. 2023; Everett et al. 2024 | teaching note drafted |
| 2 | Depth-μP in ResNets | Bordelon, Noci, Li, Hanin, Pehlevan 2023; Tensor Programs VI | planned |
| 3 | CompleteP in small transformers | Dey et al. 2025 | **Figs. 2 and 3 reproduced (depth ladder); width-and-depth ladder next** |
| 4 | CompletedP: per-module, batch, duration | Mlodozeniec et al. 2026 | planned |
| 5 | HyperP with MuonH | Ren et al. 2026 | later |

## Layout

```
hptp/      library: parameterization tables, models, optimizers, coord checks, training
suites/    one folder per suite: configs, plotting and entry points
slurm/     array runner and per-experiment launchers for Della
tests/     CPU tests (parameterization tables, coordinate checks)
results/   tidy per-run results (parquet); every figure is rebuilt from these
notes/     teaching notes (Quarto)
blog/      Quarto site for GitHub Pages
```

The parameterization (init scales, per-group learning rates, weight decay, Adam ε, multipliers) lives in one
table, `hptp/param_tables.py`, which the model code reads and the tests check against an independent
re-implementation of the paper's formulas.

## Setup

```bash
conda env create -f environment.yml
conda activate hptp   # also installs this package in editable mode
pytest
```

Rebuild the two figures above from the collected results:

```bash
python suites/s3_completep/plot_fig3.py results/della_collected/F2eta.parquet \
    --title "LR transfer across depth at fixed 300M tokens (cf. CompleteP Fig. 2, top), N = 256, 1 seed" --out results/della_collected/figs/F2eta_fig2_top.png
python suites/s3_completep/plot_fig3.py results/della_collected/A1.parquet results/della_collected/A3.parquet --gap completep --out results/della_collected/figs/fig3_final.png
```

## Acknowledgments

The code was written with the help of Claude (Anthropic's AI assistant, via Claude Code).

## License

MIT
