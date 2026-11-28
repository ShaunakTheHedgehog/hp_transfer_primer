---
title: "Suites 0 and 1: width-wise μP"
subtitle: "Teaching note: desiderata, derivations, parameterization table, and what we replicate"
format:
  html:
    toc: true
    html-math-method: mathjax
---

*Status: draft for discussion. Nothing here is final until we agree on the open questions at the end.*

This note is written as Markdown with `$...$` math and `<details>` dropdowns, so it renders in Quarto, on GitHub and in the VS Code preview.

## 0. Reading list and what each paper is for

| Paper | Role in Suites 0/1 |
|---|---|
| Yang & Hu 2021, *Feature Learning in Infinite-Width Neural Networks* (Tensor Programs IV) | The theory: abc-parameterizations, the dichotomy between kernel and feature-learning limits, μP as the unique "maximal update" choice. |
| Yang et al. 2022, *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer* | The practice: Table 3 (μP for SGD and Adam), desiderata (App. J.2), coordinate checks (App. D.1), and the MLP-on-CIFAR-10 figure we replicate (Fig. 3). |
| Yang, Simon & Bernstein 2023, *A Spectral Condition for Feature Learning* | The same result in three lines using spectral norms. This is the cleanest route to Muon. |
| Vyas et al. 2023, *Feature-Learning Networks Are Consistent Across Widths at Realistic Scales* (Pehlevan group) | Shows μP networks of different widths actually behave the same (loss curves, logits, kernels), not just that their optimal LRs coincide. Source of extra "consistency" plots. |
| Everett et al. 2024, *Scaling Exponents Across Parameterizations and Optimizers* | The honest caveat: with the right per-layer LR exponents, SP (and NTK) can transfer too, and Adam's ε must be handled. The fair claim is "SP with one global LR does not transfer". |

## 1. Setup and notation

Take an MLP with input dimension $d$ (fixed, here $3072$), hidden width $n$ (the thing we scale), and output dimension $d_\text{out}$ (fixed, here $10$):

$$
h^1 = W^1 \xi + b^1,\quad x^1 = \phi(h^1),\quad h^2 = W^2 x^1 + b^2,\quad x^2 = \phi(h^2),\quad f = W^3 x^2 .
$$

$W^1 \in \mathbb{R}^{n\times d}$ is the **input weight**, $W^2 \in \mathbb{R}^{n\times n}$ the **hidden weight**, $W^3 \in \mathbb{R}^{d_\text{out}\times n}$ the **output weight**. Biases behave like input weights whose input is the constant $1$.

**Coordinate size.** A vector $v\in\mathbb{R}^n$ has $\Theta(n^a)$-sized coordinates if $\|v\|_2^2/n = \Theta(n^{2a})$, i.e. its typical entry is of order $n^a$. Everything below is about how coordinate sizes scale with $n$, ignoring constants.

**abc-parameterization** (TP V, Def. A.2). For each parameter tensor, write the effective weight as $W = A\,w$ with $w_{ij}\sim\mathcal N(0,B^2)$ and learning rate $C$ on $w$. A parameterization is a choice of how $A$ (multiplier), $B$ (init scale) and $C$ (LR) scale with $n$ for each tensor. SP and μP are both abc-parameterizations. They differ only in these exponents.

## 2. Desiderata

These are TP V's Desiderata J.1 plus the two consequences we actually test. At **any time during training**, as $n\to\infty$:

1. **Stable activations.** Every (pre)activation vector has $\Theta(1)$-sized coordinates. Nothing blows up or vanishes with width.
2. **Stable output.** The network output is $O(1)$. It must be $\Theta(1)$ after training, but may be $o(1)$ at init.
3. **Maximal updates.** Every parameter tensor is updated as much as possible without breaking (1) or (2). Concretely, each layer's update changes its own pre-activations by $\Theta(1)$ per step, so **every layer learns features** in the limit.
4. **Width-invariant coordinate distributions.** The distribution of a typical coordinate of each activation converges as $n$ grows. This is automatic once 1–3 hold and all hidden widths scale together.

**Why these give hyperparameter transfer.** If 1–3 hold, the whole training trajectory has a well-defined, non-trivial infinite-width limit in which every layer still learns. A finite network of width $n$ is that limit plus fluctuations that shrink like $n^{-1/2}$. So the loss, viewed as a function of the hyperparameters ($\eta$, multipliers, init constants), converges as $n$ grows, and so does its minimizer. That is HP transfer.

SP with one global LR breaks this in one of two ways. At a fixed $\eta$ something blows up as $n$ grows, which breaks (1) or (2). Or you shrink $\eta$ with $n$ to prevent the blow-up, and then some layers stop moving in the limit (the kernel/NTK regime), which breaks (3). Either way the optimal $\eta$ has to move with $n$.

<details>
<summary><b>Why (1) matters, beyond "numbers shouldn't overflow"</b></summary>

If coordinates grow or shrink with $n$, a nonlinearity sees inputs of a different scale at each width. tanh becomes linear for $o(1)$ inputs and saturates for $\omega(1)$ inputs. So the function class itself changes with width, and there is no reason for the optimal HPs to stay put. ReLU is homogeneous and hides some of this, which is part of why TP V's tanh results (their Fig. 9) transfer worse at small widths. In low precision (bf16), blow-up or vanishing also costs you real bits.
</details>

<details>
<summary><b>Why (3) matters: "LR must play the same role at every width"</b></summary>

Suppose some weight matrix stays frozen at its init in the infinite-width limit for every LR. Then in the limit the LR of that layer does nothing, but at any finite width it does something. The optimal LR at width $n$ is then driven by a finite-width effect that disappears as $n$ grows, so it drifts. Requiring every layer to move by $\Theta(1)$ rules this out (TP V, App. J.2).
</details>

## 3. Derivations

### 3.1 The one fact everything rests on: CLT vs LLN

Let $x\in\mathbb{R}^n$ have $\Theta(1)$ coordinates.

- If $W$ has i.i.d. zero-mean entries of size $\sigma$ that are **independent of** $x$, then $(Wx)_i = \sum_j W_{ij}x_j$ is a sum of $n$ random-sign terms, so it has size $\sigma\sqrt n$ (**CLT**).
- If $\Delta W$ is **correlated with** $x$, as a gradient update always is ($\Delta W = -\eta\, g\, x^\top$ for one example), then $(\Delta W x)_i = -\eta\, g_i\, \|x\|^2$, and $\|x\|^2 = \Theta(n)$. The sum adds coherently, so the size is (entry size of $\Delta W$) $\times\, n$ (**LLN**).

**Consequence:** to keep $Wx$ at $\Theta(1)$, init entries should be $\Theta(n^{-1/2})$, but update entries should be $\Theta(n^{-1})$. The init and the update of the same matrix need different scalings. A single global LR plus a $1/\sqrt{\text{fan\_in}}$ init can't get both right.

<details>
<summary><b>Is one gradient step really rank one and aligned?</b></summary>

For a single example, $\nabla_W L = \delta\, x^\top$ (backprop vector times input), so the step is exactly rank one and its row space is exactly $x$. For a batch of size $B$, it's a sum of $B$ rank-one terms. Yang, Simon and Bernstein (Fig. 1) show empirically that the stable rank of the batch gradient stays small (below ~10 even for large $B$), and that its alignment with incoming activations doesn't decay much with $B$. Over many steps, $x$ is also correlated with $W$ itself through training. That's why the LLN case, not the CLT case, governs updates throughout training.
</details>

### 3.2 Deriving μP for SGD and Adam, layer by layer

We go from the output backward, because the output layer sets the size of every gradient below it. Let $\chi = \partial L/\partial f = \Theta(1)$.

<details>
<summary><b>Output weights $W^3$: LR $\propto 1/n$, init entries $\propto 1/n$</b></summary>

**Update.** $\nabla_{W^3} L = \chi\, (x^2)^\top$ has $\Theta(1)$ entries, correlated with $x^2$. A step changes the output by $\Delta W^3 x^2 = \Theta(\text{entry size of }\Delta W^3 \cdot n)$ by LLN. For this to be $\Theta(1)$ (desideratum 3, without breaking 2), $\Delta W^3$ needs $\Theta(1/n)$ entries.
- SGD: $\Delta W^3 = -\eta_3\,\chi\,x^2$ has entries $\eta_3$, so $\eta_3 = \Theta(1/n)$.
- Adam: the update is roughly sign-like with entries $\approx \eta_3$, so again $\eta_3 = \Theta(1/n)$.

**Init.** This is the subtle part. The hidden features will move by $\Delta x^2 = \Theta(1)$ per coordinate. That movement is driven by the backward signal, which is proportional to $W^3_0$, so $\Delta x^2$ is **correlated with** $W^3_0$. The resulting change in output, $W^3_0\, \Delta x^2$, is therefore an LLN sum: $\Theta(\text{entry size of } W^3_0 \cdot n)$.
- With SP init (entries $n^{-1/2}$), this is $\Theta(\sqrt n)$, so the **logits blow up after one step**. This is exactly the SP failure in TP V Fig. 5.
- To keep it $\Theta(1)$ we need $W^3_0$ entries of size $\Theta(1/n)$, i.e. init variance $\Theta(1/n^2)$. Then the output at init is $W^3_0 x^2 = \Theta(n^{-1}\sqrt n)= \Theta(n^{-1/2})\to 0$, which desideratum 2 allows.

Zero init ($W^3_0 = 0$) is the limiting case. TP V (App. D.2) recommends it because it makes the small proxy model's initial function match the infinite-width one (which is exactly 0).
</details>

<details>
<summary><b>Hidden weights $W^2$: init $\propto 1/n$ variance; LR $\Theta(1)$ for SGD, $\propto 1/n$ for Adam</b></summary>

**Init.** $W^2_0 x^1$ is a CLT sum, so entries of size $n^{-1/2}$ (variance $1/n$) give $\Theta(1)$ pre-activations. This is the same as SP.

**Backward signal.** $\partial L/\partial h^2 = (W^3)^\top\chi \odot \phi'$ has entries of size $|W^3| = \Theta(1/n)$ under μP.

**Update.** $\nabla_{W^2}L = (\partial L/\partial h^2)(x^1)^\top$ has entries $\Theta(1/n)$, correlated with $x^1$. We need $\Delta W^2$ entries of $\Theta(1/n)$ (LLN):
- SGD: $\Delta W^2 = -\eta_2\nabla$ has entries $\eta_2/n$, so $\eta_2 = \Theta(1)$.
- Adam: normalizes the gradient to $\Theta(1)$ entries, so $\eta_2 = \Theta(1/n)$.

Compare SP (output entries $n^{-1/2}$): the backward signal is $n^{-1/2}$, so SGD with $\Theta(1)$ LR gives $\Delta W^2 x^1 = \Theta(\sqrt n)$, which blows up. Adam with $\Theta(1)$ LR gives $\Theta(n)$, which blows up worse.
</details>

<details>
<summary><b>Input weights $W^1$ and biases: SGD LR $\propto n$, Adam LR $\Theta(1)$</b></summary>

**Init.** $\xi$ has fixed dimension $d$, so $W^1_0\xi$ with variance $1/d$ is $\Theta(1)$. No $n$ appears.

**Backward signal.** $\partial L/\partial h^1 = (W^2)^\top(\partial L/\partial h^2)\odot\phi'$ is a CLT sum of $n$ terms of size $n^{-1/2}\cdot n^{-1}$, giving $\Theta(1/n)$ entries.

**Update.** $\nabla_{W^1}L = (\partial L/\partial h^1)\,\xi^\top$ has $\Theta(1/n)$ entries. But $\xi$ has finite dimension, so there is no LLN gain: $\Delta W^1\xi = \Theta(\text{entry size of }\Delta W^1)$, and we need $\Theta(1)$ entries.
- SGD: entries are $\eta_1/n$, so $\eta_1 = \Theta(n)$.
- Adam: entries are $\eta_1$, so $\eta_1 = \Theta(1)$.

Biases are the same calculation with $\xi = 1$.
</details>

These three dropdowns reproduce TP V Table 3 exactly (Section 4 below). They also make the SP failure quantitative. Under SP with one global $\eta$:
- **Adam:** hidden and output layers both need $\eta \lesssim 1/n$.
- **SGD:** the output layer needs $\eta \lesssim 1/n$, and the hidden layers need $\eta\lesssim n^{-1/2}$.

So theory predicts that the largest stable global LR in SP shrinks roughly like $1/n$. TP V's Fig. 3 shows the SP optimum moving "roughly an order of magnitude" from $n=256$ to $8192$ (a $32\times$ change in width). That's a bit slower than $1/n$, because the optimum sits below the stability edge and finite-width effects matter. **We will measure this slope rather than assume it.**

### 3.3 The same result via spectral norms (Yang, Simon & Bernstein 2023)

Ask for the feature vector $h_\ell\in\mathbb{R}^{n_\ell}$ to have $\|h_\ell\|_2 = \Theta(\sqrt{n_\ell})$ (i.e. $\Theta(1)$ coordinates) and $\|\Delta h_\ell\|_2 = \Theta(\sqrt{n_\ell})$. Their **Condition 1** is

$$
\|W_\ell\|_* = \Theta\!\left(\sqrt{\tfrac{n_\ell}{n_{\ell-1}}}\right),\qquad
\|\Delta W_\ell\|_* = \Theta\!\left(\sqrt{\tfrac{n_\ell}{n_{\ell-1}}}\right),
$$

where $\|\cdot\|_*$ is the spectral norm.

<details>
<summary><b>Three-line derivation</b></summary>

1. **Upper bound.** Submultiplicativity gives $\|\Delta h_\ell\| \le \|\Delta W_\ell\|_*\|h_{\ell-1}\| + \|W_\ell\|_*\|\Delta h_{\ell-1}\| + \|\Delta W_\ell\|_*\|\Delta h_{\ell-1}\|$. Under Condition 1, every term is $\Theta(\sqrt{n_\ell})$.
2. **The bound is tight for updates.** A batch-size-1 gradient step is rank one with row space $h_{\ell-1}$, so $\|\Delta W_\ell h_{\ell-1}\| = \|\Delta W_\ell\|_*\|h_{\ell-1}\|$ exactly. This is the LLN case of §3.1 in spectral language.
3. **The bound is tight for random init when fan_out ≥ fan_in.** A Gaussian $W$ with entry std $\sigma$ has $\|W\|_*\approx\sigma(\sqrt{n_\ell}+\sqrt{n_{\ell-1}})$ and $\|Wh\|\approx\sigma\sqrt{n_\ell}\|h\|$. That gives init std $\sigma_\ell = \Theta\big(\tfrac{1}{\sqrt{n_{\ell-1}}}\min\{1,\sqrt{n_\ell/n_{\ell-1}}\}\big)$.

For SGD, the gradient's spectral norm turns out to be $\Theta(\sqrt{n_{\ell-1}/n_\ell})$, so $\eta_\ell = \Theta(n_\ell/n_{\ell-1})$. Plugging in input ($n_0=d$ fixed), hidden and output ($n_L = d_\text{out}$ fixed) gives:

| | init std | SGD LR |
|---|---|---|
| input ($d\to n$) | $\Theta(1)$ | $\Theta(n)$ |
| hidden ($n\to n$) | $\Theta(n^{-1/2})$ | $\Theta(1)$ |
| output ($n\to d_\text{out}$) | $\Theta(n^{-1})$ | $\Theta(n^{-1})$ |

This is μP again. The paper also notes that SP over-initializes any layer whose fan-out is smaller than its fan-in, the output layer above all.
</details>

**Why this matters for Muon.** Muon replaces the momentum matrix $M$ of a hidden layer with its orthogonalization $O = UV^\top$ (from $M = U\Sigma V^\top$, computed approximately with Newton–Schulz iterations). $O$ has all singular values $\approx 1$, so $\|O\|_*=1$. Condition 1 then says to take

$$
\Delta W_\ell = -\eta\,\sqrt{\tfrac{n_\ell}{n_{\ell-1}}}\;O,\qquad \eta = \Theta(1).
$$

For square hidden layers, this means a width-independent Muon LR **is already μP**.

There are two scalings in circulation, and they make different predictions:

| Muon update scale | $\|\Delta W\|_*$ for an $n\times n$ layer | Entry RMS | Prediction |
|---|---|---|---|
| spectral: $\sqrt{\max(1, n_\text{out}/n_\text{in})}$ (Jordan's Muon) | $\eta$ | $\eta/\sqrt n$ | μP-like: $\eta^*$ flat in $n$ |
| "match AdamW RMS": $0.2\sqrt{\max(n_\text{out},n_\text{in})}$ (Moonshot) | $0.2\,\eta\sqrt n$ | $0.2\,\eta$ | SP-Adam-like: $\eta^*\propto n^{-1/2}$ for hidden layers |

That's a clean, cheap experiment for Suite 1. *I still need to check the exact current forms of both rules against their sources before we code them (flagged in §7).*

### 3.4 The abc-symmetry: one parameterization, many tables

TP V gives three tables (3, 8, 9) that look different but train identically. The reason:

<details>
<summary><b>Lemma J.1 and its two-line proof</b></summary>

Let $W = A\,w$, $w_0\sim\mathcal N(0,B^2)$, with LR $C$ on $w$. Then $\partial L/\partial w = A\,\partial L/\partial W$.

- **SGD:** $\Delta W = A\,\Delta w = -C A^2\,\partial L/\partial W$. The trajectory of $W$ depends only on $AB$ (the init of $W$) and $CA^2$. So $(A,B,C)\to(A\theta, B/\theta, C/\theta^2)$ leaves training unchanged.
- **Adam:** the update to $w$ is invariant to rescaling its gradient (when $\epsilon\approx 0$), so $\Delta W = -AC\cdot(\text{normalized step})$. The trajectory depends only on $AB$ and $AC$. So $(A,B,C)\to(A\theta,B/\theta,C/\theta)$ leaves it unchanged.
- **With Adam's ε:** the gradient of $w$ scales by $\theta$, so exactness also needs $\epsilon\to\epsilon\,\theta$.

**Example.** The output layer in Table 3 has $A=1$, $B^2=1/n^2$, $C_\text{Adam}=\eta/n$. Taking $\theta=1/n$ gives $A=1/n$ (a $1/\text{fan\_in}$ output multiplier), $B^2 = 1$, $C_\text{Adam}=\eta$. That's Table 8.
</details>

We'll turn this lemma into a **unit test**: train the Table 3 form and the Table 8 form for a few steps from the same seed and assert the logits agree to float precision. It catches implementation bugs, and it's a nice demonstration that "init scale vs multiplier vs LR" is partly a choice of coordinates.

## 4. The parameterization table (Suites 0/1)

Width $n$, base width $n_0$ (TP V uses $n_0=128$), $\tilde n = n/n_0$, input dim $d=3072$, output dim $10$.

**Base-width convention.** Every $n$ in TP V Table 3 is written as $\tilde n$, with constants chosen so that **μP equals SP at $n = n_0$** (TP V Eq. 4). Then "tune at $n_0$, transfer to $n$" is literal.

**Table form.** We implement the **Table 3 (no multipliers) form** as the canonical one, because it is literally TP V Fig. 3's setup. The **Table 8 form** (output multiplier $1/\tilde n$, as in the `mup` package) is implemented only as the cross-check in §3.4.

| Param group | SP: init var | SP: SGD LR | SP: Adam LR | μP: init var | μP: SGD LR | μP: Adam LR | μP (Table 8 form): multiplier / init var / SGD LR / Adam LR |
|---|---|---|---|---|---|---|---|
| Input weight $W^1$ ($n\times d$) | $1/d$ | $\eta$ | $\eta$ | $1/d$ | $\eta\,\tilde n$ | $\eta$ | $1$ / $1/d$ / $\eta\tilde n$ / $\eta$ |
| Biases $b^1,b^2$ | $0$ | $\eta$ | $\eta$ | $0$ | $\eta\,\tilde n$ | $\eta$ | $1$ / $0$ / $\eta\tilde n$ / $\eta$ |
| Hidden weight $W^2$ ($n\times n$) | $1/n$ | $\eta$ | $\eta$ | $1/n$ | $\eta$ | $\eta/\tilde n$ | $1$ / $1/n$ / $\eta$ / $\eta/\tilde n$ |
| Output weight $W^3$ ($10\times n$) | $1/n$ | $\eta$ | $\eta$ | $1/(n\tilde n)$ or $0$ | $\eta/\tilde n$ | $\eta/\tilde n$ | $1/\tilde n$ / $1/n_0$ or $0$ / $\eta\tilde n$ / $\eta$ |
| Output multiplier | $1$ | | | $1$ | | | $1/\tilde n$ (×tunable $\alpha_\text{out}$) |
| Momentum $\beta$ / Adam $\beta_1,\beta_2$ | const | | | const | | | const (TP V App. B.3) |
| Adam $\epsilon$ (added after $\sqrt{v}$) | const | | | should scale like each group's gradient size. By §3.2 that is $\propto 1/\tilde n$ for input weights, biases and hidden weights, and constant for output weights in this form. (Our derivation; TP V App. B.3 states "$1/\text{fan\_in}$" for ε added after the square root.) | | | see §5 |
| Weight decay | not used at first ($\lambda=0$) | | | see §5 | | | |
| Muon, hidden $W^2$ only | — | — | — | $1/n$ | Muon LR $\eta_M\sqrt{n_\text{out}/n_\text{in}}$, $\eta_M$ const | | (vector-like params use the Adam column) |

**Muon in an MLP.** Muon only handles matrix-like (hidden) weights. $W^1$, $W^3$ and the biases use AdamW with the μP Adam column. That's standard practice, and it means a Muon run always has two LR groups ($\eta_M$ and $\eta_\text{Adam}$).

**SP for Suites 0/1** = LeCun-normal init (variance $1/\text{fan\_in}$), zero biases, one global LR. This is TP V's Eq. 2 SP. PyTorch's default `nn.Linear` (uniform with variance $1/(3\,\text{fan\_in})$ and non-zero biases) differs only by constants, so it's the same parameterization in the scaling sense. We use TP V's version for fidelity.

## 5. Things the papers disagree on or leave open

1. **Adam ε.** TP V assumes ε is negligible. Everett et al. show that with fixed ε, gradients of wide layers can shrink below ε, so Adam quietly turns into SGD for those layers. This hits mean-field/μP hardest. Their fixes are per-layer ε scaling or Adam-atan2 (no ε at all). At our widths (≤ 8192, fp32 optimizer state) it may not bite, so **we measure it**: a coordinate-check panel of $\epsilon/\sqrt{\hat v}$ per layer across widths.
2. **Weight decay under μP.** TP V says AdamW's decoupled decay is "automatically scaled correctly", which implies λ is width-independent. But PyTorch AdamW applies decay as $\eta_\text{layer}\lambda W$, and μP's hidden LR is $\eta/\tilde n$. So the per-step shrinkage, and the EMA timescale $\tau = 1/(\eta_\text{layer}\lambda)$, grows with width. Wang & Aitchison argue $\tau$ is what should stay fixed, which would mean scaling λ with $\tilde n$ for hidden layers. These two positions disagree, and Suite 4 is where we test it. In Suites 0/1, $\lambda = 0$.
3. **SP isn't dead.** Everett et al. report that SP with per-layer LR exponents (derived under "full alignment") matches or beats μP on their transformers. The single-global-LR SP baseline is still the right one to replicate TP V, but the blog should say that **"per-layer LR exponents" is the real lesson, and μP is one consistent way to set them**. An optional extra: run Everett's SP+per-layer-LR prescription as a third curve.
4. **Consistency, not just transfer.** Vyas et al. show μP models of different widths agree on whole loss curves, logits and kernels on "easy" online tasks, while narrower models fall behind later on harder tasks. It's worth checking how true this is for our CIFAR-10 MLP: wide-enough widths should overlap, narrow ones should peel off.

## 6. What we replicate: figure spec

### Suite 0: TP V Fig. 3 (left SP, right μP)

| Item | Paper | Our choice | Source / note |
|---|---|---|---|
| Model | 2-hidden-layer MLP, ReLU, biases (Eq. 2) | same | `mup` example drops biases. We follow the paper. |
| Data | CIFAR-10, 20 epochs | full train set, flattened to 3072, normalized to $[-1,1]$ | normalization from `mup/examples/MLP` |
| Loss | cross-entropy | same | |
| Optimizer | "SGD" | SGD, momentum 0.9, batch 64, constant LR, no weight decay | from `mup/examples/MLP` defaults. The paper doesn't say. **Open question.** |
| Widths | 256 … 8192 | 256, 512, 1024, 2048, 4096, 8192 | |
| Base width | $n_0 = 128$ | same | |
| LR grid | x-axis spans $\log_2\eta\in[-14,-2]$ | step 0.5 → 25 values | |
| y-axis | "Training Loss" | train loss averaged over the final epoch (same as `mup` example), plus test accuracy logged | |
| Seeds | not stated | 1 seed on the full grid + 3 seeds for the 5 LRs around each width's optimum | for the $\eta^*$-vs-$n$ fit |
| Output init | random (Eq. 3) | random $1/(n\tilde n)$, as in the paper. Zero init as a second run. | TP V App. D.2 |

**Our quantitative add-on:** for each width and parameterization, fit a parabola to loss vs $\log_2\eta$ around the minimum to get $\eta^*(n)$, then plot $\log_2\eta^*$ vs $\log_2 n$ with bootstrap CIs over seeds. Predicted: slope ≈ 0 for μP, clearly negative for SP. Our prior: somewhere between $-1/2$ and $-1$, per §3.2.

### Coordinate checks

| Figure | What is plotted | Settings | Source |
|---|---|---|---|
| C1 (replicate `mup` coord check) | mean $\lvert x\rvert$ of each layer's pre-activation output ($h^1$, $h^2$, logits) vs width, one panel per step $t=1,2,3$ ($t=1$ is the forward pass at init) | widths $2^7$–$2^{13}$, 5 seeds, SGD lr 0.1 (large on purpose), tanh, same batch every step | `mup/coord_check.py` + MLP example |
| C2 (TP V Fig. 5 style, adapted to the MLP) | std of $(x_t - x_0)$ for $h^1, h^2$, logits, $t=0..4$ | Adam, lr $10^{-3}$ | TP V Fig. 5 (shown there for a transformer) |
| C3 (spectral, Yang–Simon–Bernstein Fig. 2) | relative feature change $\lVert h^2-h^2_0\rVert/\lVert h^2_0\rVert$, relative spectral weight change $\lVert W^2-W^2_0\rVert_*/\lVert W^2_0\rVert_*$, output-layer alignment $\lVert W^3 x^2\rVert/(\lVert W^3\rVert_*\lVert x^2\rVert)$, after training | SP, μP, and NTK param | their Fig. 2 |
| C4 (extra) | per-step $\lVert\Delta W_\ell\rVert_*/\sqrt{n_\ell/n_{\ell-1}}$ for each layer | AdamW, SGD, Muon (both scalings) | Condition 1 directly. Most useful for Muon. |
| C5 (extra) | $\epsilon/\sqrt{\hat v}$ per layer vs width | Adam | Everett ε issue |

### Suite 1 figures (after Suite 0 passes)

- **T1:** Fig. 3-style LR transfer for **AdamW** (μP Adam column vs SP), same grid and widths. *This is the main result.*
- **T2:** same for **Muon** (hidden) + AdamW (vector-like), with the two Muon scalings from §3.3 as SP-like vs μP-like.
- **T3:** transfer of the other μTransferable HPs from TP V Table 2: output multiplier $\alpha_\text{out}$ and init std $\sigma$ (TP V Fig. 4 style, 1-D sweeps at fixed $\eta$), and momentum $\beta$ / Adam $\beta_1$.
- **T4:** "wider is better": final train loss vs width at fixed $\eta$, SP vs μP.
- **T5 (Vyas-style consistency):** training curves across widths at the transferred $\eta$, plus relative RMSE of test logits against the widest model.
- **(Optional) T6:** Everett SP + per-layer LR as a third parameterization in T1.

**Compute.** The widest MLP has ≈92M parameters, so one 20-epoch run is roughly $6\times 92\text{M}\times 10^6 \approx 5.5\times10^{14}$ FLOPs, seconds of A100 compute. Data loading dominates unless CIFAR-10 sits on the GPU as a tensor, which we'll do. Suite 0 is ≈350 runs and Suite 1 a few times that, comfortably under the ~100 GPU-h budget if several small runs share a GPU or use MIG slices.

## 7. Open questions for us to settle

1. **SGD details for Suite 0.** Momentum 0.9 / batch 64 (`mup` example) or plain SGD? The paper only says "SGD". I lean toward the `mup` defaults, since that code produced their MLP figures, but we can't confirm it.
2. **Biases:** keep them (paper Eq. 2) or drop them (`mup` example)? I lean toward keeping them.
3. **Output init:** replicate with random $1/(n\tilde n)$ init (Eq. 3) and add zero init as an ablation, or just use zero init (App. D.2)?
4. **Muon scalings:** I'll check the exact current Muon (Jordan) and Moonshot formulas, and whether Muon should touch the $3072\to n$ input layer (I think not), before writing the Muon table rows into code.
5. **Weight decay:** stay at $\lambda=0$ in Suites 0/1 and leave the TP V vs Wang–Aitchison question to Suite 4? (I'd say yes.)

## 8. Check your understanding

1. In SP with Adam and one global LR, which layer forces the LR down first as $n$ grows, and at what rate? What about SGD?
2. Why does μP initialize the output layer *smaller* than SP even though SP's output is perfectly fine at init?
3. Under μP with SGD, why does the **input** layer need an LR growing like $n$, while Adam's input LR is constant?
4. Using Lemma J.1, convert the μP hidden-weight row for Adam into a form with a multiplier of $n^{-1/2}$. What are the init variance and LR?
5. A Muon update for an $n\times n$ layer has entry RMS $\eta/\sqrt n$, yet the layer still learns features at $\Theta(1)$. Reconcile this with the claim that μP-Adam hidden updates need entries of size $1/n$.
6. Vyas et al. find wider μP nets are better at every point in training on online tasks but not always offline. Why might the offline (multi-epoch) case differ, and does that matter for our 20-epoch CIFAR-10 runs?
