# Ladder A primer: batch size, training steps, weight decay, and the open decisions

Written 2026-11-29, before any Ladder A runs. Sources, all read in full text:
- CompleteP: Dey et al. 2025, arXiv 2505.01618 v4, Sec. 4 (Fig. 3), App. G.1, Table 4, Figs. 11-12.
- McCandlish, Kaplan, Amodei 2018, "An Empirical Model of Large-Batch Training", arXiv 1812.06162 (Sec. 2.2-2.3, Table 1, App. A).
- Kaplan et al. 2020, "Scaling Laws for Neural Language Models", arXiv 2001.08361 (Sec. 1, 5.1, 6.1).
- Wang & Aitchison 2025 (ICML), "How to set AdamW's weight decay as you scale model and dataset size", arXiv 2405.13698 v3.
- Bergsma et al. 2025 (NeurIPS), "Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training", arXiv 2505.13738. These are the CompleteP authors' own follow-up. Read from the HTML version. Exponents are verbatim; I could not verify the fit constants, so I don't use them.

The short version of `notes/suite03_completep.md` §6.2 still stands. This note goes deeper into *why*, and lists what we still have to decide.

---

## Part 1. How batch size and number of steps are set

### 1.1 Only one real choice

Fix the model and the amount of data $D$ (in tokens). One step uses $B$ sequences of $T = 2048$ tokens, so

$$
D = B \cdot T \cdot S .
$$

Once $D$ is fixed, choosing the batch size $B$ fixes the number of steps $S$, and vice versa. So there is only one real decision, and the question is how to make it well.

For Fig. 3, $D$ is fixed first, at 20 tokens per parameter (Chinchilla). Then $B$ comes from a formula (Eq. 46), and $S = D/(BT)$ follows. The rest of Part 1 explains where the formula comes from.

### 1.2 The intuition: a gradient from a batch is a poll

The true gradient $G$ is the average over all possible training examples. We never see it. Each step we estimate it from $B$ examples, like a poll estimates an election result from $B$ voters.

- Each example gives its own gradient: the true $G$ plus that example's own noise. The spread of that noise is the per-example covariance $\Sigma$.
- Averaging $B$ of them keeps the signal $G$ and divides the noise variance by $B$ (McCandlish Eq. 2.2).
- So the batch gradient's relative error is (McCandlish Eq. 2.10)

$$
\frac{\mathbb E\,|G_\text{est} - G|^2}{|G|^2} = \frac{B_\text{simple}}{B},
\qquad B_\text{simple} = \frac{\operatorname{tr}\Sigma}{|G|^2}.
$$

$B_\text{simple}$, the **noise scale**, is the batch size at which noise and signal are the same size.

- **Batch far below the noise scale:** each step's direction is mostly noise. Doubling the batch halves the noise and roughly doubles the useful progress per step. You finish in half the steps with the same total data, so the extra batch costs nothing.
- **Batch far above the noise scale:** the estimate is already clean. Doubling the batch barely improves the direction, but you still pay for twice the examples. That data is wasted.

### 1.3 The math: one noisy step on a quadratic (McCandlish Sec. 2.2)

Near the current point, model the loss as a quadratic with Hessian $H$. Take a step of size $\epsilon$ along the noisy gradient. The expected loss after the step is (Eq. 2.5)

$$
\mathbb E[L(\theta - \epsilon G_\text{est})] = L - \epsilon|G|^2 + \tfrac12\epsilon^2\Big(G^\top H G + \frac{\operatorname{tr}(H\Sigma)}{B}\Big).
$$

The linear term is the progress, and it doesn't care about noise. The quadratic term is the price of overshooting, and noise adds to it. Minimizing over $\epsilon$ gives (Eqs. 2.6-2.8)

$$
\epsilon_\text{opt}(B) = \frac{\epsilon_\text{max}}{1 + B_\text{noise}/B},\qquad
\Delta L_\text{opt}(B) = \frac{\Delta L_\text{max}}{1 + B_\text{noise}/B},\qquad
B_\text{noise} = \frac{\operatorname{tr}(H\Sigma)}{G^\top H G}.
$$

If $H$ is proportional to the identity, $B_\text{noise} = B_\text{simple}$. In practice the paper finds they usually differ by a modest constant factor.

What this says:
- The progress per step goes like $B/(B + B_\text{noise})$. It grows linearly while $B \ll B_\text{noise}$ and saturates when $B \gg B_\text{noise}$.
- At $B = B_\text{noise}$ you get half the best possible progress per step.
- The best learning rate follows the same curve. For SGD it grows linearly with $B$ and then flattens. The paper reports that for **Adam** the best learning rate grows more slowly, roughly like $B^{0.5}$ to $B^{1}$ depending on the task, and flattens somewhat *below* the noise scale (Sec. 3, App. A.3). This matters for Ladder A (§1.7).

### 1.4 The trade-off between steps and data (McCandlish Sec. 2.3)

Add up the per-step progress over a whole run. To reach a target loss, the number of steps $S$ and the number of examples $E = BS$ satisfy (Eq. 2.11)

$$
\Big(\frac{S}{S_\text{min}} - 1\Big)\Big(\frac{E}{E_\text{min}} - 1\Big) = 1 .
$$

The two limits:
- $S_\text{min}$ is the fewest steps possible, which takes an enormous batch.
- $E_\text{min}$ is the fewest examples possible, which takes a tiny batch.

Their ratio defines the **critical batch size** (Eq. 2.12):

$$
B_\text{crit} = \frac{E_\text{min}}{S_\text{min}} \approx B_\text{noise}\ \text{(averaged over training)} .
$$

Writing $S = S_\text{min}(1 + B_\text{crit}/B)$ and $E = E_\text{min}(1 + B/B_\text{crit})$ makes the trade-off concrete:

| batch | steps needed | data needed |
|---|---|---|
| $B = B_\text{crit}/4$ | $5\,S_\text{min}$ | $1.25\,E_\text{min}$ |
| $B = B_\text{crit}$ | $2\,S_\text{min}$ | $2\,E_\text{min}$ |
| $B = 4B_\text{crit}$ | $1.25\,S_\text{min}$ | $5\,E_\text{min}$ |

Training at $B_\text{crit}$ is the balanced choice: at most a factor of 2 from the best on either axis. Small batches save data and cost wall-clock time; large batches do the reverse.

### 1.5 Why the critical batch grows as the model gets better

$B_\text{noise} = $ noise ÷ signal. As training approaches the bottom of the loss, the true gradient $G$ shrinks, but individual examples still disagree about as much as before. So the noise scale rises during training, and a better model wants a bigger batch.

McCandlish's Table 1 shows how large these numbers get. For Billion Word language modelling, the critical batch is about 700 tokens early in training and about 100,000 tokens averaged over the run.

**Kaplan et al. 2020 (Sec. 5.1)** measured this for Transformer language models. They found the critical batch depends only on the loss reached, not separately on model size (their Fig. 10), and fit

$$
B_\text{crit}(L) \approx \frac{2\times10^{8}\ \text{tokens}}{L^{1/0.21}} \qquad (\text{Eq. 5.3; doubles for every }{\approx}13\%\text{ drop in loss}).
$$

Converted to our sequences of 2048 tokens (loss in nats):

| loss reached | 4.4 | 4.0 | 3.8 | 3.5 | 3.3 | 3.0 |
|---|---|---|---|---|---|---|
| Kaplan $B_\text{crit}$ (sequences) | 84 | 133 | 169 | 251 | 332 | 522 |

As a sanity check, Ladder A's batches run from 32 to 232 sequences, the same order of magnitude. Kaplan's fit is for WebText2 with their tokenizer, though, and a loss value on one dataset doesn't mean the same thing on another. So this is only a ballpark check, not a prescription.

### 1.6 From "loss" to "compute": where Eq. 46 comes from

Along the compute-efficient frontier, the loss is itself a power law in compute $C$. Combining that with $B_\text{crit}(L)$ gives a power law in compute. Kaplan Sec. 6.1 reports, for compute-efficient training:

$$
N \propto C^{0.73},\qquad B \propto C^{0.24},\qquad S \propto C^{0.03}.
$$

That last exponent is the surprising and useful one: **the number of steps barely changes with scale.** Bigger budgets go into bigger models and bigger batches, not more steps. Kaplan says it "may even be consistent with an exponent of zero."

CompleteP App. G.1 follows the same reasoning (citing McCandlish, Kaplan, DeepSeek LLM and Porian et al. 2024) and uses its own fit, in sequences, against training FLOPs $F$:

$$
B = \operatorname{round}_8\big(\max(32,\ 0.7857\,F^{0.1527} - 306.8)\big). \qquad (46)
$$

Our earlier work (teaching note §6.2) reconstructed the paper's FLOP count from Table 5, so our $B$ matches Table 5 exactly. For Ladder A:

| $L$ | tokens (20 TPP) | $B$ | steps | warmup (10%) |
|---|---|---|---|---|
| 2 | 0.546B | 32 | 8335 | 834 |
| 4 | 0.578B | 32 | 8817 | 882 |
| 8 | 0.641B | 32 | 9781 | 978 |
| 16 | 0.767B | 48 | 7807 | 781 |
| 32 | 1.020B | 88 | 5661 | 566 |
| 64 | 1.526B | 152 | 4901 | 490 |
| 128 | 2.537B | 232 | 5339 | 534 |

As Kaplan predicts, the steps stay in a narrow band (4.9k-9.8k), while the batch grows 7× and the data 4.6×. The three shallowest models sit on Eq. 46's floor of 32.

### 1.7 What this means for reading Fig. 3

The parameterization theory (CompleteP §2) holds the batch and the number of steps fixed. Fig. 3 doesn't: the batch, the steps, the data and λ all change with depth. Two consequences:

1. **A batch confound.** With Adam, the best learning rate grows roughly like $B^{0.5}$ to $B^{1}$ below the critical batch (McCandlish). From $L = 8$ to $L = 128$ our batch grows 7.25×. That alone could push $\eta^*$ up by about 1.4 to 2.9 octaves, for reasons that have nothing to do with depth. Fewer steps and the λ rule push in other directions. So a flat $\eta^*(L)$ in Fig. 3 means "depth transfer, *and* these effects are small or cancel." That's the practical question (can I tune at L = 2 and train big?), and it's what the paper means by "compute-efficient HP transfer". Fig. 2 remains the clean test.
2. **Flatter curves.** The paper finds the 20-TPP curves much flatter than Fig. 2 (Finding 3), so optimum shifts may be small and noisy. Panel 4 (loss at the L = 2 optimum vs depth) is the more robust readout.

### 1.8 A newer view, and caveats

- **Power Lines (Bergsma et al. 2025, same group).** They argue that both the best batch and the critical batch are power laws in the *number of tokens* $D$, not in compute or loss: $B_\text{opt} \propto D^{0.4}$ and $B_\text{crit} \propto D^{0.5}$, independent of model size (their Finding 5). Across our ladder, $D$ grows 4.65×, so a D-based rule would grow the batch about 1.8× (and $B_\text{crit}$ about 2.2×), while Eq. 46 grows it 7.25×. The reason is that deep models cost more FLOPs per token, and Eq. 46 counts FLOPs. Eq. 46 may therefore give our deep models batches that are proportionally larger than the newer view suggests. For a *replication* we should still use Eq. 46, since it's what Fig. 3 used. The difference is worth one sentence in the write-up.
- Kaplan's and McCandlish's numbers come from other datasets, tokenizers and optimizers.
- McCandlish's theory is derived for SGD and only applied empirically to Adam ("mixed results" when Adam's preconditioning is included).
- Power Lines reports that noise-scale estimates of $B_\text{crit}$ can be systematically biased.

---

## Part 2. Weight decay through τ_EMA

### 2.1 The idea (Wang & Aitchison)

With PyTorch's AdamW, every step does $W \leftarrow (1 - \eta\lambda)W - \eta\,u$. Unrolled, the weights are an exponential moving average of the recent updates $u$, with a memory of $\tau_\text{iter} = 1/(\eta\lambda)$ steps. Measured as a fraction of the whole run:

$$
\tau_\text{EMA} = \frac{1}{\eta\,\lambda\,S}\quad\Longleftrightarrow\quad \lambda = \frac{1}{\tau_\text{EMA}\,\eta\,S}.
$$

- $\tau_\text{EMA} = 0.14$ means the final weights mostly reflect the last 14% of updates.
- Too large a $\tau_\text{EMA}$ (little decay) keeps old, noisy updates.
- Too small a $\tau_\text{EMA}$ forgets useful learning.

Wang & Aitchison found that the best $\tau_\text{EMA}$ moves much less than the best $\lambda$ when model or data size changes. They tested ResNet-18 and ViT on CIFAR-10 and ImageNet, and NanoGPT 124M and 8-layer GPTs of width 256-1024 on OpenWebText. So $\tau_\text{EMA}$ is the right quantity to tune and transfer.

### 2.2 What CompleteP actually did (App. G.1, Table 4, Figs. 11-12)

**Confirmed: they tuned $\tau_\text{EMA}$ once and then held it fixed.**

- **Fig. 11:** SP/µP at $L = 6$, widths 768/1088/1536, a grid over $\eta$ and $\lambda$. The best $\tau_\text{EMA}$ stays put across $\eta$ and width.
- **Fig. 12:** a $\tau_\text{EMA}$ sweep for µP, $\alpha = 0.5$ and CompleteP at three shapes: $(N, L) = (768, 10)$, $(256, 90)$, $(1088, 14)$. They adopt **$\tau_\text{EMA} = 0.1407$ for every scheme**. In their words it is "close to optimal for all parameterizations".
- They also admit it "seems slightly off" for µP and CompleteP, and that "aspect ratio affects the optimal $\tau_\text{EMA}$".
- **Then, for every run:** $\lambda_\text{base} = 1/(0.1407\,\eta_\text{base}\,S)$. That means $\lambda$ changes with depth (through $S$) and along the η sweep (Table 4: λ "Vary"). So **Fig. 3's x-axis moves $\eta$ at fixed $\tau_\text{EMA}$, not at fixed $\lambda$.**
- They note one weakness themselves: $\tau_\text{EMA}$ uses the peak learning rate and ignores the decay schedule. They argue this is fine when every run uses the same schedule, which ours do.

So they didn't tune separately per scheme for the final runs. They tuned at shapes much larger than our base ($P_\text{non-emb}$ of tens of millions; ours at $L = 2$ is 1.6M) and on SlimPajama.

**Power Lines adds one thing.** The best $\tau_\text{EMA}$ depends on tokens per parameter, roughly $\propto \text{TPP}^{-0.5}$. They report about 0.21 for a 610M model at 20 TPP. Ladder A trains every depth at exactly 20 TPP, so a single $\tau_\text{EMA}$ across depths is what that law predicts, which is reassuring. It also means Fig. 2's setting (2-40 TPP, λ = 0) and Ladder A's are not comparable for weight decay.

### 2.3 Do I agree with tuning τ_EMA first? Yes, with one change

I agree we should tune $\tau_\text{EMA}$ on our own data. FineWeb-Edu, our small base model and our tokenizer setup all differ from theirs, and doing it is cheap.

**My pushback is on tuning it "for each parameterization."**

- **At $L = L_\text{base} = 2$ the three schemes are the same network.** Every depth factor is $(L/2)^{\cdot} = 1$. So at the base there is only *one* $\tau_\text{EMA}$ to find.
- **Tuning it separately per scheme at larger depths is tuning a hyperparameter at the big model.** That's exactly what HP transfer is meant to avoid, and it would hide part of what Fig. 3 is testing.

The version I'd propose mirrors the η protocol: **tune at the base, then test whether it transfers.** (The grids below are the first proposal; the agreed ones are in Part 4, items 9-10, and recipe §7a.)

1. **τ0 (tune at the base).** At $L = 2$, a small 2-D grid of $\tau_\text{EMA} \in \{0.035, 0.07, 0.14, 0.28, 0.56\}$ plus $\lambda = 0$, crossed with $\eta \in \{2^{-9}, 2^{-8}, 2^{-7}, 2^{-6}\}$: 24 runs.
   - This also checks Wang & Aitchison's claim that the best $\tau_\text{EMA}$ doesn't depend on $\eta$.
   - It gives us $\eta^*(L_\text{base})$ at the chosen $\tau$, which centres the A1 grid.
   - Cost: about 1.1 h per run on a MIG slice, so 2 waves and about 2.5 hours of wall clock.
2. **τ1 (does τ transfer with depth?).** At $\eta^*(L_\text{base})$, sweep the five τ values for each scheme at two depths, $L = 16$ and $L = 64$: 30 runs.
   - If the best τ stays put for CompleteP and drifts for the others, that's a *finding* about transfer, analogous to their Fig. 12. We report it rather than re-tune.
   - Cost: about 60 MIG-hours plus 60 A100-hours, about 9 hours of wall clock. Using $L = 32$ instead of 64 cuts the A100 part to about 20 A100-hours. The wall clock stays about the same, because the $L = 16$ runs on MIG slices take the longest.
3. **A1 onward** uses the τ chosen at the base for every scheme and depth.

### 2.4 One subtlety worth knowing: α = 0.5 forgets more slowly with depth

PyTorch's AdamW decays by $\eta_\text{group}\lambda$ per step. The paper gives hidden weights no depth factor on $\lambda$ (App. D.4; our teaching note §2.6). Each scheme's hidden learning rate carries $(L/2)^{\alpha - 1}$. So the hidden weights' actual memory is

$$
\tau_\text{hidden} = \tau_\text{EMA}\cdot (L/2)^{1-\alpha}.
$$

- **CompleteP ($\alpha = 1$) and SP/µP (no depth factor):** the same at every depth.
- **$\alpha = 0.5$:** grows like $\sqrt{L/2}$. At $L = 128$ the hidden weights average over 8× more of the run than at $L = 2$.

This is how the paper defines $\alpha = 0.5$, so we keep it. But it's a second mechanism, besides its shrinking hidden LR, that could make deep $\alpha = 0.5$ models look worse at 20 TPP. If τ1 shows α = 0.5's best τ moving down with depth, this is the likely reason.

Also, for the record:
- LayerNorm gains and biases are never decayed.
- The embedding and unembedding decay with $\lambda_\text{base}$.

---

## Part 3. Everything else in Ladder A, for discussion

For each item: what's currently planned, my recommendation, and the question for you.

1. **Model and sizes.** $N = 256$, $d_\text{head} = 64$, $L \in \{2, \dots, 128\}$, $\sigma = 0.02$. Same architecture as F2. *No change proposed.*

2. **Tokens: 20 × total parameters.**
   - At small $L$ the embeddings dominate: $L = 2$ has 27.3M total but only 1.6M non-embedding parameters, so it sees 340 tokens per *non-embedding* parameter.
   - The paper's Table 5 implies it counted total parameters.
   - Kaplan counts non-embedding parameters; Chinchilla counts total.
   - *Recommendation:* keep total (fidelity to the paper).

3. **Batch: Eq. 46 with the paper's FLOP count.**
   - *Recommendation:* keep it (Part 1).
   - *Optional, cheap addition:* log the gradient noise scale $B_\text{simple}$ in every run, using McCandlish's two-batch estimator (App. A.1). During gradient accumulation the first micro-batch's gradient is already sitting in memory. Its norm, together with the full-batch norm we already compute, gives unbiased estimates of $|G|^2$ and $\operatorname{tr}\Sigma$, for one extra norm per step.
   - That would let us check directly, on our own data, whether Eq. 46's batches sit near the critical batch. That's a nice blog figure.
   - *Question:* add it (a small code change, plus tests)?

4. **Steps, warmup, schedule.** $S = D/(BT)$; warmup 10% (the 375M-token cap never binds); linear decay to 0. *No change proposed.*

5. **Weight decay.**
   - Plan: τ0 and τ1 as in §2.3, then $\lambda = 1/(\tau\,\eta\,S)$ per run.
   - *Question:* do you agree with "tune at the base, test transfer at depth" rather than per-scheme tuning?
   - *Question:* τ1 at $L \in \{16, 64\}$ or the cheaper $\{16, 32\}$?

6. **η grid.**
   - Old plan: $2^{-11}, \dots, 2^{-5}$ (7 values).
   - Proposal: centre it on τ0's $\eta^*(L_\text{base})$, from 3 octaves below to 3 above.
   - Reason: F2 found $\eta^* = 2^{-7}$ at $L = 2$, and α = 0.5 wanting up to $2^{-5}$ at depth. The larger batches at depth may push optima up (§1.7). So the top of the old grid may be too low.
   - The existing rule stays: if an optimum lands on the grid's edge, add a point.

7. **Gradient clipping.**
   - Provisional: clip the global norm at 1.0, as in the authors' code (the paper never states it).
   - For clipping: it protects the high-η runs.
   - Against clipping:
     - the global norm grows with parameter count, so clipping fires more often in deeper models, which is a depth-dependent effect;
     - F2 had no clipping and was clean.
   - Every run logs the fraction of clipped steps.
   - *Question:* keep 1.0, or run without clipping to stay closer to the theory? (I lean slightly towards 1.0 for fidelity to the authors' code.)

8. **Seeds.**
   - A1 uses seed 0 only. A2 (seeds 1-2 at the 3 best η per cell) is about 98 runs and 130 A100-hours.
   - Given the "flatter curves" warning, Ladder A is where extra seeds matter most.
   - *Question:* run A2 right after A1, or defer it as in F2?

9. **$L = 128$ (A3).**
   - 12.8 A100-hours per run, on a whole A100 without gradient checkpointing.
   - Plan: after A1, 3-4 η per scheme. That's $\eta^*(L_\text{base})$ plus a bracket around the η* extrapolated from L ≤ 64, about 12 runs and 150 A100-hours (two waves, about 26 hours of wall clock).
   - Runs fit under the 24-hour limit, and requeue is tested if not.
   - *Question:* is a partial grid at L = 128 acceptable? (The full 7 η × 3 schemes would be about 270 A100-hours.)

10. **A0 coordinate gate.** Short runs at Ladder A's settings (with λ now non-zero), as for F2. *No change.*

11. **Hardware.**
    - Planned split:
      - $L \le 16$ on MIG slices: about 1.1 / 1.5 / 2.1 / 3.9 hours per run;
      - $L = 32$ and $64$ on whole A100s: about 1.3 / 4.1 hours;
      - $L = 128$ on whole A100s: 12.8 hours.
    - `make_configs.py` still uses the old GPU rule for Ladder A, so it needs an `A_HW` table like F2's. That's a small code change, tested with a dry run before anything is submitted.

12. **Data.** The largest run uses 2.54B of the 2.8B tokens we have, in a single pass. Fine for this ladder. Anything longer (e.g. more than 20 TPP) would need more shards downloaded.

13. **Evaluation.** As in F2: `eval_points = 10` marks every tenth of training, so 9 periodic evaluations on 1M tokens; the 10th mark is the last step, where the final evaluation on the whole 20M-token held-out split takes its place (corrected after the 2026-11-29 audit).

14. **Budget and wall clock (rough; this was the first proposal, see Part 4 item 10 and recipe §7a for the agreed plan's ≈ 330 MIG-h + 300 A100-h and ≈ 37 h).**

| phase | runs | GPU-hours | wall clock |
|---|---|---|---|
| τ0 | 24 | ~26 MIG-h | ~2.5 h |
| τ1 | 30 | ~60 MIG-h + ~60 A100-h | ~9 h |
| A0 | 72 short | ~5 | ~1 h |
| A1 | 112 | ~165 MIG-h + ~115 A100-h | ~14 h |
| A3 | ~12 | ~150 A100-h | ~26 h |
| A2 (if now) | ~98 | ~130 | ~12 h |

    That's about 3-4 days end to end, with τ0 → τ1 → A1 → A3 in sequence, since each phase depends on the one before.

15. **What counts as success.** As in the paper:
    - CompleteP's η* is flat across depth (within the one-octave noise we saw in F2);
    - at $\eta^*(L_\text{base})$, CompleteP's loss falls steadily with depth, while SP/µP and α = 0.5 fall less or turn up.

    The confound in §1.7 means a small drift in everyone's η* is not, by itself, a failure.

---

## Part 4. Decisions (2026-11-29)

1. **Gradient noise scale:** log $B_\text{simple}$ in every run (McCandlish's two-batch estimator: first micro-batch vs full batch). This needs a small code change plus tests.
2. **τ_EMA:** tune at the base, then test whether it transfers.
   - τ0 is a τ × η grid at $L = 2$.
   - τ1 is a τ sweep per scheme at $L \in \{16, 32\}$, run at $\eta^*(L_\text{base})$.
   - All later phases use τ0's best τ. A drift found in τ1 is reported as a finding; we don't re-tune.
3. **η grid (A1):** ~~7 values, one octave apart, centred on τ0's $\eta^*(L_\text{base})$~~ (superseded by item 10: the fixed grid $2^{-11}, \dots, 2^{-4}$). The edge rule is kept: if an optimum lands on the edge, add a point.
4. **Clipping:** global norm 1.0 for every scheme. The fraction of clipped steps is logged.
5. **Seeds:** seed 0 only, as in F2. A2 (seeds 1-2) is deferred with F2seeds (recipe §13). The paper states no seed count and shows no error bars.
6. **$L = 128$ (A3):** per scheme, $\eta^*(L_\text{base})$ (the panel-4 point) plus a bracket around the η* extrapolated from the smaller depths: $\{r-1, r, r+1\}$ around the rounded prediction, or the four nearest grid points when the prediction falls exactly between two of them, plus a neighbour on each side of the grid point nearest a parabola-vertex extrapolation (made explicit 2026-12-01 after the code audit; recipe §7a.6). Overlaps are merged. On the A1 results that is 4 η per scheme, 12 runs. The edge rule applies.
7. **Schedule and throttle:** AT0 and A0 together; then A1 and AT1 together; then A3. The whole-A100 throttle is 12 (MIG stays at Della's cap of 14).
   - With 12 whole A100s, A3's ~12 runs fit in one wave. Starting A3 early would no longer save time, because the whole-A100 pool is the bottleneck either way.
   - So A3 keeps the original extrapolation over L ∈ {8, 16, 32, 64}, not the L ≤ 32 shortcut floated earlier.
   - The full recipe is in `notes/suite03_recipe.md` §7a.
8. **AT0 η range widened** to 2^-10..2^-6 (5 values, so 30 runs, not 24; superseded by item 9). The best η at 20 TPP may sit lower than F2's 2^-7: the batch is smaller (32 vs 128) and there are more steps.
9. **Revised grids, 2026-11-29 (your changes).**
   - AT0's τ grid: quarter decades from 0.01 to 0.562 (8 values: 0.01, 0.0178, 0.0316, 0.0562, 0.1, 0.178, 0.316, 0.562) plus λ = 0, crossed with η from 2^-10 to 2^-5 (6 values; η widened in item 10, so AT0 is 72 runs, about 6 h at %14).
   - A0 uses τ = 0.1 (a round value on the grid). Over 10 steps it makes no difference.
   - Ties in AT0 (within 0.01 nats) go to the τ closest to 0.1.
   - AT1 uses the 5 grid values centred on τ* (±2 quarter decades, a factor of about 3 each way).
   - AT0 and A0 use the Fig. 3 batch, steps and warmup (Eq. 46). The best τ depends on how long training runs, so it has to be tuned at the length we use.
   - Eq. 46 is CompleteP's own fit, not ours. We keep it for comparability and check it against our measured noise scale B_simple, instead of fitting our own batch law.
10. **η grid widened, 2026-11-29 (your call).** AT0 and A1 both use the fixed grid η ∈ {2^-11, ..., 2^-4} (8 values). AT0 becomes 72 runs; A1 becomes 128 runs and no longer centres on η*(L_base). AT0 is kept, and its τ* sets τ for A1 and everything after it. Cost: about 6 more hours of wall clock (≈ 37 h in total before queue waits), ≈ 330 MIG-h + 300 A100-h.
11. **AT0 result, 2026-11-30.** τ* = 0.178 and η*(L_base) = 2^-7, both interior. τ = 0.178, 0.316 and 0.562 tie within 0.01 nats, and the tie goes to 0.178 (closest to 0.1). A1 runs every depth and scheme at τ = 0.178; AT1 tests τ ∈ {0.056, 0.1, 0.178, 0.316, 0.562} at η = 2^-7. The value is pinned in `make_configs.py` (`A_TAU_STAR`).
