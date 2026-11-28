# hp_transfer_primer

Replicating hyperparameter transfer results, from width-wise μP to CompletedP:
tune learning rates and init scales on a small model, then show they carry over
to a much larger one.

Work in progress. Each suite goes: desiderata and derivations, a
parameterization table, coordinate checks, transfer plots, then a blog section.

| Suite | Topic | Main reference | Status |
|---|---|---|---|
| 0 | Pipeline check: MLP on CIFAR-10, SP vs μP | Yang et al. 2022 (Tensor Programs V) | teaching note drafted |
| 1 | Width μP (AdamW, SGD, Muon) | Tensor Programs V; Vyas et al. 2023; Everett et al. 2024 | teaching note drafted |
| 2 | Depth-μP in ResNets | Bordelon, Noci, Li, Hanin, Pehlevan 2023; Tensor Programs VI | planned |
| 3 | CompleteP in small transformers | Dey et al. 2025 | planned |
| 4 | CompletedP: per-module, batch, duration | Mlodozeniec et al. 2026 | planned |
| 5 | HyperP with MuonH | Ren et al. 2026 | later |

## Layout

```
hptp/      library: parameterization tables, models, optimizers, coord checks, training
suites/    one folder per suite: configs and entry points
slurm/     array runner and per-experiment launchers for Della
tests/     CPU tests (parameterization tables, coordinate checks)
results/   tidy per-run results (parquet); every figure is rebuilt from these
notes/     teaching notes (Quarto)
blog/      Quarto site for GitHub Pages
```

## Setup

```bash
conda env create -f environment.yml
conda activate hptp   # also installs this package in editable mode
pytest
```

## License

MIT
