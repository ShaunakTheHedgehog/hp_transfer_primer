---
title: "Suite 3: depth-wise transfer with CompleteP"
subtitle: "Teaching note: desiderata, derivations, parameterization table, and what we replicate"
format:
  html:
    toc: true
    html-math-method: mathjax
---

*Status: draft for discussion. Not published. The plan this note follows is the approved Suite 3 plan (Sections 1-3); the paper is Dey et al. 2025, "Don't be lazy: CompleteP enables compute-efficient deep transformers", arXiv 2505.01618 v4.*

Like the Suite 1 note, this is Markdown with `$...$` math and `<details>` dropdowns, so it renders in Quarto, on GitHub and in the VS Code preview. Each derivation sits in a dropdown; the result it forces is stated outside the dropdown.

## 0. What this suite asks, and notation

Suite 1 asked how to scale hyperparameters with **width** so the optimal learning rate stays put. Suite 3 asks the same question for **depth**. The CompleteP paper's claim is that one specific choice, a residual multiplier $L^{-1}$ plus a few LR and ε corrections (Table 1), makes the optimal $\eta$ stable from 2 to 128 layers, and that the usual alternatives (no depth control, or $L^{-1/2}$) do not.

**Model.** A pre-LN decoder-only transformer with $L$ layers. Each layer has an attention block and an MLP block, and each block is a residual branch:

$$
h^{\ell+1} = h^{\ell} + m_L^{-\alpha}\,\mathcal F_\ell\big(\mathrm{LN}(h^\ell);\theta^\ell\big),\qquad h^\ell\in\mathbb R^{N}.
$$

So there are $2L$ residual blocks. Constant factors like this 2 never matter below.

**Multipliers.** $m_N = N/N_\text{base}$ and $m_L = L/L_\text{base}$, with $N_\text{base}=256$, $L_\text{base}=2$. Every rule is written relative to a base model, so **at $m_N = m_L = 1$ all schemes are the same model** and "tune at the base, transfer to the big model" is literal.

**Base hyperparameters** (Sec. 3, App. G): $\sigma_\text{base} = 0.02$, $\eta_\text{base} = 2^{-8}\approx 0.0039$, $\epsilon_\text{base} = 10^{-16}$, AdamW $\beta = (0.9, 0.95)$, and $\lambda_\text{base}$ set from $\tau_\text{EMA} = 0.1407$ (§2.6).

**Hidden** means every linear layer inside the blocks: the Q, K, V and output projections, and the two MLP matrices (width $4N$). Their biases are the **hidden biases**. **Block LN** is the pre-LN inside each block; **final LN** is the one before the unembedding.

**Size notation.** "$\Theta(\cdot)$" is about scaling in $N$ and $L$ with everything else fixed. A vector $v\in\mathbb R^N$ has $\Theta(c)$ coordinates if $\|v\|_2/\sqrt N = \Theta(c)$.

**The schemes.** $\alpha$ indexes the residual multiplier $m_L^{-\alpha}$.
- **SP/µP**: $\alpha = 0$, no depth control. In the depth ladder $m_N = 1$, so SP and µP are the same model; the paper labels these curves "SP/µP".
- **$\alpha = 0.5$**: the Hayou / Yang et al. choice, with the paper's LN and bias LR fixes.
- **CompleteP**: $\alpha = 1$.

## 1. Desiderata

These are the paper's three desiderata (Sec. 6), split into the five properties we actually check. All statements hold at any time during training as $N\to\infty$ and $L\to\infty$.

1. **Stable initialization** (paper's D1). Every residual-stream vector has $\Theta(1)$ coordinates at init: $\tfrac1N\|h^\ell\|_2^2 = \Theta(1)$ for every $\ell$, and the output $f = O(1)$.
2. **$\Theta(1)$ logits after training.** The output moves by $\Theta(1)$ when we train, no more and no less. This is the output half of the paper's D2 (embedding and unembedding updates contribute $\Theta(1)$), and it is where the width rules from Suite 1 live.
3. **Maximal residual-stream update per block** (paper's D2). One step of training on block $\ell$ alone changes $h^{\ell+1}$ by $\Theta(1/L)$ per coordinate. Summed over all $L$ blocks, the final residual stream moves by $\Theta(1)$. No block is frozen and no block dominates. In symbols, $\tfrac{1}{\sqrt N}\|\Delta_{\theta^\ell}h^{\ell+1}\|_2 = \Theta(1/L)$. The paper prints a squared norm here; §2.3 explains why the unsquared form is what it means.
4. **Complete (non-lazy) feature learning** (paper's D3, new in this paper). No layer's representation is asymptotically linear in any subset of earlier parameters. Each block stays as nonlinear in its own weights as the base model's blocks are.
5. **Stability as $L\to\infty$.** The change of the final residual stream over training, $\|h_L^t - h_L^1\|$, stays bounded as depth grows. This follows from 1 and 3 once *every* parameter group (weights, biases, LN gains) obeys 3, and it is exactly what the coordinate check (Fig. 7) measures.

**Why these give HP transfer.** If 1-3 and 5 hold, training has a well-defined limit as $N, L\to\infty$ in which every block still moves. A finite model is that limit plus corrections that shrink with $N$ and $L$, so loss as a function of $\eta$ converges, and so does its minimizer. Desideratum 4 is the paper's extra ingredient. Several values of $\alpha$ satisfy 1-3 and 5, but only $\alpha = 1$ keeps the *kind* of learning the same at every depth (§2.5). If a deep model's blocks become nearly linear while a shallow model's blocks are nonlinear, the LR that is optimal for the shallow model has no reason to be optimal for the deep one.

**What each failure looks like.**

| scheme | 1 (init) | 2 (logits) | 3 (per-block 1/L) | 4 (non-lazy) | 5 (stable in L) |
|---|---|---|---|---|---|
| SP/µP ($\alpha=0$, LR has no depth factor) | stream variance grows with $L$ (pre-LN: linearly) | ok (final LN + µP) | each block moves $h$ by $\Theta(1)$, total $\Theta(L)$ | not lazy, but see 5 | **fails**: Fig. 7 col. 1 grows with $L$ |
| $\alpha=0.5$ from the literature (no LN/bias fix) | ok | ok | weights ok; **biases and LN gains move $h$ by $\Theta(L^{-1/2})$ per block** | lazy | **fails**: Fig. 7 col. 2 |
| $\alpha=0.5$ (Table 1) | ok | ok | ok | **lazy**: nonlinear part $\propto L^{-1/2}$ | ok |
| CompleteP ($\alpha=1$) | ok | ok | ok | ok | ok |

## 2. Derivations

Each subsection states what the desideratum forces, then gives the argument in a dropdown. The arguments are the paper's heuristics (App. C and D), with the steps filled in. Two facts from Suite 1 do most of the work:

- **CLT vs LLN.** A sum of $N$ terms with random signs has size $\sqrt N$ times a term. A sum of $N$ terms that are correlated (as a gradient update always is with the activations that produced it) has size $N$ times a term.
- **AdamW normalizes.** With small ε, an AdamW update has entries of size $\Theta(\eta_\text{group})$ no matter how big the raw gradient is. So under AdamW, "choose the update size" and "choose the LR" are the same thing.

### 2.1 Stable initialization forces $\alpha \ge 1/2$ and hidden init variance $\sigma^2/m_N$

**Result.** Hidden weights get variance $\sigma_\text{base}^2/m_N$ (as in µP), embeddings get $\sigma_\text{base}^2$ with no fan-in factor (one-hot inputs), and the residual multiplier must have $\alpha\ge 1/2$.

<details>
<summary><b>Derivation (App. C.1, plus the pre-LN version)</b></summary>

**Width.** A hidden matrix multiplies a $\Theta(1)$-coordinate input independent of it at init, so each output coordinate is a CLT sum of $N$ terms of size (entry std). Entry std $\propto N^{-1/2}$, i.e. variance $\sigma^2_\text{base}/m_N$, keeps it $\Theta(1)$. The embedding reads a one-hot token, so there is no sum and its variance is just $\sigma_\text{base}^2$ (Table 1, footnote 2).

**Depth, the paper's model.** Take a residual MLP with one weight per block, $h^{\ell+1} = h^\ell + L^{-\alpha}W^\ell\phi(h^\ell)$, $W^\ell_{ij}\sim\mathcal N(0,\sigma_W^2/N)$. Let $H^\ell = \tfrac1N\|h^\ell\|^2$. Each new branch is independent of $h^\ell$ at init, so the cross term averages out and at large $N$

$$
H^{\ell+1} = H^\ell + L^{-2\alpha}\sigma_W^2\,\mathbb E_{h\sim\mathcal N(0,H^\ell)}\phi(h)^2 .
$$

For ReLU, $\mathbb E\phi(h)^2 = H^\ell/2$, so $H^{L} = \big(1 + \tfrac{\sigma_W^2}{2}L^{-2\alpha}\big)^{L} H^0$. As $L\to\infty$ this tends to $H^0$ if $\alpha>1/2$, to $e^{\sigma_W^2/2}H^0$ if $\alpha = 1/2$, and to $\infty$ if $\alpha<1/2$ (Eq. 11). So **$\alpha\ge 1/2$**.

**Depth, pre-LN.** In our model each branch sees $\mathrm{LN}(h^\ell)$, which has $\Theta(1)$ coordinates whatever the size of $h^\ell$. So each branch output is $\Theta(1)$ and the growth is additive, not multiplicative: $H^{L} = H^0 + \sum_\ell L^{-2\alpha}\,\Theta(1) = H^0 + \Theta(L^{1-2\alpha})$. Same conclusion, $\alpha\ge1/2$. For SP/µP ($\alpha = 0$) the stream variance grows linearly in $L$. The final LN rescales it before the unembedding, so the logits are fine, but each block's share of the stream shrinks like $L^{-1/2}$ and its effective input scale drifts with depth.

**Note on $\alpha = 1/2$ vs $\alpha>1/2$.** At $\alpha = 1/2$ the limit still depends on $\phi$ and $\sigma_W$. For $\alpha>1/2$ the residual stream at init becomes trivial in the limit ($H^L\to H^0$): the branches add nothing at init. That is fine, because what we care about is what they add during training (§2.3, §2.5).
</details>

### 2.2 $\Theta(1)$ logits: the width rules for the output, and the attention scale

**Result.** The unembedding keeps init variance $\sigma_\text{base}^2$ and LR $\eta_\text{base}$ but gets a forward multiplier $m_N^{-1}$: logits $= x_L W_\text{unemb}^\top / m_N$. Attention logits use $q\cdot k/d_\text{head}$. None of this depends on depth, and in Ladder A ($m_N=1$) all of it is inactive.

<details>
<summary><b>Derivation (µP, as in Suite 1, in Table 1's multiplier form)</b></summary>

Write $f = m_N^{-1} W h$ with $W$ entries of size $\sigma$ and $h$ the final-LN output ($\Theta(1)$ coordinates).

- **At init.** $Wh$ is a CLT sum, $\Theta(\sigma\sqrt N)$, so $f = \Theta(N^{-1/2}) \to 0$. Allowed by desideratum 1 ($f = O(1)$).
- **Update of $W$.** The AdamW step $\Delta W$ has entries $\Theta(\eta)$ and is correlated with $h$, so $\Delta W h$ is an LLN sum, $\Theta(\eta N)$. After the $m_N^{-1}$ multiplier, $\Theta(\eta)$: constant LR on the unembedding gives a $\Theta(1)$ change.
- **Change of $h$.** $\Delta h$ is driven by the backward signal $W^\top\chi$, so it is correlated with $W$, and $W\Delta h$ is also an LLN sum, $\Theta(\sigma N)$. After $m_N^{-1}$, $\Theta(1)$.

Without the multiplier (SP), both terms are $\Theta(N)$ and the logits blow up with width. This is the Suite 1 story in Table 1's coordinates; by the abc-symmetry (Suite 1 §3.4), "multiplier $1/m_N$, variance $\sigma^2$" is the same parameterization as "no multiplier, variance $\sigma^2/m_N^2$" for AdamW, provided ε is rescaled too.

**Attention.** Once training correlates $q$ and $k$, $q\cdot k$ is an LLN sum over $d_\text{head}$ coordinates, so $1/d_\text{head}$ (not $1/\sqrt{d_\text{head}}$) keeps attention logits $\Theta(1)$ as heads get wider. The paper writes "$Q^\top K/N$ for all parameterizations". With $d_\text{head}$ fixed at 64, we read this as $1/d_\text{head}$. At fixed $d_\text{head}$ the choice is only a constant, but it must be the same constant in every scheme, or SP/µP would not equal µP at $m_N=1$ (see §4).
</details>

### 2.3 Maximal update per block forces hidden LR $\eta\,m_N^{-1}m_L^{\alpha-1}$

**Result.** For AdamW, hidden weights get LR $\eta_\text{base}\,m_N^{-1}\,m_L^{\alpha-1}$ (Eq. 18). Each block then moves the residual stream by $\Theta(1/L)$, and the $L$ blocks add up coherently to $\Theta(1)$.

Two things are worth noticing before the derivation. For **CompleteP the depth factor is $m_L^{0} = 1$**: the hidden LR is plain µP, and the $1/L$ comes entirely from the residual multiplier. For **$\alpha = 0.5$** the hidden LR shrinks like $m_L^{-1/2}$.

**Exact statement we test.** For each residual block $\ell$ (attention or MLP), hold the block's input $h^\ell$ fixed and apply one optimizer step to that block's parameters only:

$$
\Delta_{\theta^\ell}h^{\ell+1} \;:=\; m_L^{-\alpha}\Big[\mathcal F_\ell\big(\mathrm{LN}(h^\ell);\,\theta^\ell+\Delta\theta^\ell\big) - \mathcal F_\ell\big(\mathrm{LN}(h^\ell);\,\theta^\ell\big)\Big],
\qquad
\frac{1}{\sqrt N}\,\big\|\Delta_{\theta^\ell}h^{\ell+1}\big\|_2 = \Theta\!\left(\frac1L\right),
$$

equivalently $\tfrac1N\|\Delta_{\theta^\ell}h^{\ell+1}\|_2^2 = \Theta(1/L^2)$. For the embedding and unembedding, $\tfrac1N\|\Delta W^0x\|_2^2 = \Theta(1)$ and $\tfrac1N\|\Delta W^L h^L\|_2^2 = \Theta(1)$. Because the per-block changes are aligned across depth, these combine into the aggregate condition the paper derives from (App. C.2, Eq. 17): $\tfrac{1}{\sqrt N}\|h^L(t) - h^L(0)\|_2 = \Theta(1)$.

<details>
<summary><b>Audit: the paper prints $\tfrac1N\|\Delta_{\theta^\ell}h^{\ell+1}\|_2^2\in\Theta(1/L)$. Why we read it as $\Theta(1/L^2)$</b></summary>

Taken literally, the printed condition says each block moves the stream by $L^{-1/2}$ per coordinate. Every other place in the paper says $1/L$:

1. **The prose of Desideratum 2** (p. 8) says each residual block's weights contribute order $1/L$ to feature movements.
2. **The Sec. 6 setup** (p. 8) says the LR must be $\eta^\ell = \Theta(L^{\alpha-1})$ so that the residual stream entries change by $\Theta(1)$. One block then moves the stream by $L^{-\alpha}\cdot N\cdot N^{-1}L^{\alpha-1} = L^{-1}$ per coordinate.
3. **App. C.2, Eq. 17-18** (p. 19). The weight-update term in $h^L$ is $L^{-\alpha}N\sum_\ell\eta^\ell\sum_{t'}v^\ell$. The text says the $v^\ell$ are strongly correlated across layers, so the sum over $L$ layers is $\Theta(L)$. With Eq. 18's LR, each block's term is $\Theta(L^{-1})$ and the total is $\Theta(1)$.
4. **The toy model, Eq. 6** (p. 10). The linearized change from one block is said to have the correct order $\Theta(L^{-1})$, as an unsquared per-coordinate size.
5. **App. D.2** (p. 20, before Eq. 20). The bias and weight updates are sized to give the desired $\tfrac1L$ increment in the residual stream.

**Consistency check.** If the literal reading were intended, step 2 would give $L^{-\alpha}N\eta = L^{-1/2}$, i.e. $\eta = N^{-1}L^{\alpha-1/2}$. For CompleteP that is an LR growing like $\sqrt L$, which contradicts Table 1 and Eq. 18. And $L$ aligned contributions of $L^{-1/2}$ would sum to $\sqrt L$, contradicting Eq. 17's $\Theta(1)$. (The literal reading would only be self-consistent if block contributions added like independent random vectors, which App. C.2 explicitly rules out.)

**The same stray square appears one paragraph earlier** (p. 8): for $\alpha = 0.5$ and $\mathcal F = W\phi(h)$ the paper requires $\|\Delta W\phi(h)\|^2/\|h\|_2^2 = \Theta(L^{-0.5})$. The branch before its multiplier must move by $L^{\alpha-1} = L^{-0.5}$, so the unsquared ratio is $\Theta(L^{-0.5})$. Squared, it would be $L^{-1/4}$.

**A sign typo right after Desideratum 2** (p. 9): the text says D2 determines $\eta = \Theta(L^{1-\alpha})$. Everywhere else (Sec. 6 setup, Eq. 18, Eq. 21, Eq. 31, Table 1) it is $L^{\alpha-1}$.

All three slips are identical in arXiv v1-v4 (checked 2026-11-27 against the HTML of each version).
</details>

<details>
<summary><b>Derivation (App. C.2)</b></summary>

Take one hidden matrix in block $\ell$, feeding the branch: $h^{\ell+1} = h^\ell + L^{-\alpha}W^\ell\phi(h^\ell)$.

**One block.** An AdamW step gives $\Delta W^\ell$ with entries $\Theta(\eta_\ell)$, and (one example) it is the rank-one direction $g^{\ell+1}\phi(h^\ell)^\top$ normalized entrywise. Applied to the same $\phi(h^\ell)$, it is an LLN sum over $N$ coordinates:

$$
\Delta_{W^\ell} h^{\ell+1} = L^{-\alpha}\,\Delta W^\ell\phi(h^\ell) = \Theta\big(L^{-\alpha}\, N\,\eta_\ell\big)\ \text{per coordinate}.
$$

Desideratum 3 asks for $\Theta(1/L)$, so $L^{-\alpha}N\eta_\ell = L^{-1}$, i.e. $\eta_\ell = N^{-1}L^{\alpha-1}$. In base-relative form, $\eta_\ell = \eta_\text{base}\,m_N^{-1}m_L^{\alpha-1}$.

**All blocks.** The backward signals $g^\ell = \partial\mathcal L/\partial h^\ell$ are strongly correlated across layers, because the residual path carries them through unchanged: $g^\ell = g^{\ell+1} + L^{-\alpha}\dot\phi(h^\ell)\odot (W^{\ell\top} g^{\ell+1})$ (Eq. 12). So the $L$ per-block contributions to $h^L$ point the same way and add coherently:

$$
h^L(t) = \underbrace{h^0 + L^{-\alpha}\textstyle\sum_\ell W^\ell(0)\phi(h^\ell(t))}_{\text{stable by §2.1}} \;+\; \underbrace{L^{-\alpha}N\textstyle\sum_\ell \eta_\ell \sum_{t'<t} v^\ell(t,t')}_{L\,\cdot\,L^{-\alpha}N\eta_\ell \;=\; \Theta(1)} ,
$$

with $v^\ell = \Theta(1)$ (Eq. 15-17). A total of $\Theta(1)$ is what we want. (Had the contributions been uncorrelated, $L$ terms of size $1/L$ would sum to $L^{-1/2}\to0$ and deep models would stop moving.)

**Why "per block" and not "per layer, as in µP".** µP asks each layer's own weights to change its pre-activations by $\Theta(1)$. In a residual net of growing depth that would make the stream move by $\Theta(L)$. Desideratum 3 is the depth-aware version: each block gets its fair share, $1/L$ (paper Sec. 6). At fixed depth $\Theta(1/L) = \Theta(1)$ and it reduces to µP.

**SP/µP.** With $\alpha = 0$ and $\eta_\ell = \eta_\text{base}/m_N$, each block moves the stream by $\Theta(1)$ and the total is $\Theta(L)$. That is the growth in Fig. 7, column 1.
</details>

### 2.4 The same argument for biases and LayerNorm gives LR $\eta\,m_L^{\alpha-1}$

**Result.** Hidden biases and block-LN gains/biases get LR $\eta_\text{base}\,m_L^{\alpha-1}$, with no width factor (Eq. 21, 24). The final LN, embedding and unembedding keep $\eta_\text{base}$ (Table 1).

This is the paper's practical discovery (App. B). Earlier $\alpha = 0.5$ prescriptions ([6,7,8], as the paper reads them) corrected only the weight LRs. With bias and LN LRs left at $\eta_\text{base}$, each block moves the stream by $\Theta(L^{-1/2})$ instead of $\Theta(1/L)$, and by $\Theta(L^{1/2})$ in total if the moves align across blocks (the C.2 assumption). The paper shows this only as a coordinate-check failure: the activation change after the last residual addition grows with depth over 10 steps (Fig. 7, column 2; fixed in column 3). It reports no loss or divergence for this variant, and the $L^{-1/2}$ and $\sqrt L$ counts are ours, not the paper's. **For $\alpha = 1$ the correction is $m_L^0 = 1$**: the corrected and uncorrected recipes coincide, which is why CompleteP never needed it. The form $\eta_\text{base}\,m_L^{\alpha-1}$ is $\eta \propto L^{\alpha-1}$ with the constant fixed at $L_\text{base}$: $\eta = \eta_\text{base}(L/L_\text{base})^{\alpha-1}$.

<details>
<summary><b>Derivation (App. D.2-D.3)</b></summary>

**Bias.** $h^{\ell+1} = h^\ell + L^{-\alpha}\big(W^\ell\phi(h^\ell) + b^\ell\big)$. A bias is like a weight whose input is the constant 1: there is no sum over $N$, so no LLN gain. An AdamW step changes $b^\ell$ by $\Theta(\eta_b)$ per coordinate and the stream by $L^{-\alpha}\eta_b$. Setting this to $1/L$ gives $\eta_b = L^{\alpha-1}$ with no $N$ factor. Compare the weights, which needed the extra $N^{-1}$ to cancel the LLN sum (Eq. 20-21).

**LN gain and bias inside a block.** $\mathrm{LN}(h) = \hat h\odot g + b$ feeds the branch. Changing $g$ by $\Theta(\eta_g)$ changes the branch input by $\Theta(\eta_g)$ per coordinate, which (being driven by the backward signal) passes through the branch with a $\Theta(1)$ gain and is scaled by $L^{-\alpha}$. Same count as the bias: $\eta_g = \eta_{b} = L^{\alpha-1}$ (Eq. 24).

**Final LN.** Its output feeds the unembedding directly, with no $m_L^{-\alpha}$ in between. Write the logits as $f = m_N^{-1}W_\text{unemb}(\hat h_L\odot g + b)$. An AdamW step changes $g$ by $\Theta(\eta_g)$ per coordinate. That change is driven by the gradient $\hat h_L\odot(W_\text{unemb}^\top\chi)$, so it is correlated with $W_\text{unemb}$. Then $W_\text{unemb}(\hat h_L\odot\Delta g)$ is an LLN sum, $\Theta(N\eta_g)$, and after $m_N^{-1}$ the logits move by $\Theta(\eta_g)$. Desideratum 2 asks non-residual blocks for a constant-order contribution, so $\eta_g = \Theta(1)$: **final-LN LR $\eta_\text{base}$, no width or depth factor.** This is the same answer the paper gives for the first and last *weights and biases* in Eq. 22.

**Eq. 25 vs Table 1.** App. D.3 Eq. 25 says the first and last LN should move by $\Theta(L^{\alpha-1})$, the same as the hidden LNs in Eq. 24. That contradicts the derivation above, Eq. 22, and Table 1, which gives the final LN $\eta_\text{base}$. The history explains it:
- In **arXiv v1**, Table 1's final-LN row was $\eta_\text{base}m_L^{\alpha-1}$, matching Eq. 25.
- From **v2 on**, Table 1 says $\eta_\text{base}$, but Eq. 25 was never updated (it is identical in v1-v4).
- The **authors' code** puts `ln_f` in its own param group with `lr_scale = 1.0` (no depth or width factor), the emb/unemb Adam ε, and no weight decay.

So the corrected Table 1 and the code agree, and Eq. 25 is a leftover. We use LR $\eta_\text{base}$ for the final LN in every scheme (`hptp/param_tables.py` already does). The choice only matters for $\alpha = 0.5$, where the v1 rule would shrink the final-LN LR by $m_L^{-1/2}$ (a factor 8 at $L = 128$). For CompleteP both rules give $\eta_\text{base}$. Our model has no "first" LN (no LN on the embedding), so the $\ell = 0$ half of Eq. 25 does not apply.

**Init.** LN gains start at 1 and biases at 0, as in the authors' code. Table 1's "Pre-LN init var $\sigma^2$" row is not meant literally (§4).
</details>

### 2.5 Complete feature learning singles out $\alpha = 1$

**Result.** Within one block, the part of the update that is nonlinear in the block's own parameters, relative to the linear part, scales like $L^{\alpha-1}$. It is $\Theta(1)$ only for $\alpha = 1$. For $\alpha = 0.5$ every block becomes linear in its own parameters as $L\to\infty$: it is **lazy**, like a layer in the NTK regime.

<details>
<summary><b>Derivation (Sec. 6, Eq. 4-7)</b></summary>

**Definition.** Linearize $h^\ell$ in a parameter subset $\theta$ around init: $h^{\text{lin},\theta} = h(\theta_0) + \langle\nabla_\theta h|_{\theta_0},\theta-\theta_0\rangle$. Layer $h^\ell$ is *lazy* in $\theta$ if the true change and the linearized change agree asymptotically:

$$
\frac{|\Delta_\theta h^\ell - \Delta_\theta h^{\ell,\text{lin},\theta}|}{|\Delta_\theta h^{\ell,\text{lin},\theta}|} = o(1)\quad\text{as } N, L\to\infty.
$$

(This is the paper's Eq. 4.)

**Toy model.** Width 1, two weights per block: $h^{\ell+1} = h^\ell + L^{-\alpha}W^\ell_{(2)}W^\ell_{(1)}h^\ell$. By §2.3 each weight moves by $\Delta W = \Theta(L^{\alpha-1})$. Expand the change exactly (the block is bilinear, so the expansion stops at second order):

$$
\Delta_{\theta^\ell}h^{\ell+1} = L^{-\alpha}\Big(\underbrace{W_{(2)}h\,\Delta W_{(1)} + W_{(1)}h\,\Delta W_{(2)}}_{\Theta(L^{\alpha-1})}\Big) + L^{-\alpha}\underbrace{h\,\Delta W_{(1)}\Delta W_{(2)}}_{\Theta(L^{2(\alpha-1)})}.
$$

The first term is the linearized change, $\Theta(L^{-1})$, as desideratum 3 wants. The second term is the nonlinear part, $\Theta(L^{\alpha-2})$. Their ratio is $L^{\alpha-1}$:

- $\alpha = 1$: ratio $\Theta(1)$. Each block is as nonlinear in its parameters at $L = 128$ as at $L = 2$.
- $\alpha = 0.5$: ratio $\Theta(L^{-1/2})$. Going from $L=2$ to $L=128$ shrinks the nonlinear part by $64^{1/2} = 8$.

The same counting holds for any bounded-depth block, including attention and wide MLPs: the $k$-th order term is $\Theta(L^{-\alpha}\cdot L^{k(\alpha-1)})$ (Eq. 7). Only $\alpha = 1$ keeps all orders on the same footing as the first.

**Why this should matter for transfer.** The optimal $\eta$ at the base depth is tuned to a mix of linear and nonlinear dynamics in each block. If that mix changes with depth, so may the optimum. The paper's Fig. 6 measures Eq. 4 directly in the toy model: $\alpha = 0.5$ approaches the linearization at rate $L^{-1/2}$, $\alpha = 1$ stays flat, and SP/µP diverges at large depth.

**Caveat.** This is a heuristic. It explains why $\alpha=1$ is different. It does not prove that laziness is what breaks transfer for $\alpha = 0.5$. Our per-block laziness figure (§5, E2) is a direct check in the real model.
</details>

### 2.6 Weight decay: $\lambda\cdot m_N$ for hidden weights, no depth factor

**Result.** Hidden weights use decoupled decay $\lambda_\text{base}\cdot m_N$ (App. D.4). With PyTorch's AdamW, where decay per step is $\eta_\text{group}\lambda_\text{group}$, the hidden weights then decay by $\eta_\text{base}\lambda_\text{base}\,m_L^{\alpha-1}$ per step, independent of width. $\lambda_\text{base}$ itself comes from $\tau_\text{EMA} = (\eta_\text{base}\lambda_\text{base}n_\text{steps})^{-1} = 0.1407$ (App. G.1, following Wang & Aitchison).

<details>
<summary><b>Derivation (App. D.4)</b></summary>

One AdamW step on a hidden matrix, as a sign-like update plus decay:

$$
\Delta W^\ell\phi(h^\ell) = -\eta_\ell\Big[\tfrac{1}{Z}\odot g^{\ell+1}\phi(h^\ell)^\top\Big]\phi(h^\ell) \;-\; \eta_\ell\lambda\,\underbrace{W^\ell\phi(h^\ell)}_{\Theta(1)} .
$$

The gradient term is an LLN sum: $\Theta(\eta_\ell N)$. The decay term has no sum: $\Theta(\eta_\ell\lambda)$. Both carry the same $\eta_\ell = \eta_\text{base}L^{\alpha-1}/N$, so the depth factor cancels between them. Matching them leaves only the $N$ from the LLN sum: $\lambda = \Theta(N)$, i.e. $\lambda_\text{base}\,m_N$. No depth correction.

**EMA view.** AdamW's decoupled decay makes the weights an exponential moving average of recent updates with timescale (in steps) $1/(\eta_\text{group}\lambda_\text{group})$. For hidden weights that is $1/(\eta_\text{base}\lambda_\text{base}m_L^{\alpha-1})$. For CompleteP this is the same at every width and depth.

**How $\lambda$ is set per run.** $\tau_\text{EMA}$ measures that timescale as a fraction of training: $\lambda_\text{base} = 1/(\tau_\text{EMA}\,\eta_\text{base}\,n_\text{steps})$. Two consequences:
- $n_\text{steps}$ differs across depths (Eq. 46 batch sizes), so $\lambda_\text{base}$ differs per depth.
- In an $\eta$ sweep, $\lambda_\text{base}$ is recomputed for each $\eta$ so that $\tau_\text{EMA}$ stays at 0.1407 (Table 4 lists $\lambda$ as "Vary" for Fig. 3). So the Fig. 3 x-axis moves $\eta$ at fixed $\tau_\text{EMA}$, not at fixed $\lambda$.

Example: at $L=2$ (8.3k steps), $\eta = 2^{-8}$ gives $\lambda_\text{base} = 1/(0.1407\cdot 2^{-8}\cdot 8300)\approx 0.22$.
</details>

### 2.7 AdamW ε: $\epsilon\,m_N^{-1}m_L^{-\alpha}$ in blocks, $\epsilon\,m_N^{-1}$ outside

**Result.** ε should scale like the gradients it is added to: $\epsilon_\text{base}\,m_N^{-1}m_L^{-\alpha}$ for every parameter in a residual block, and $\epsilon_\text{base}\,m_N^{-1}$ for embedding and unembedding (Eq. 40; v4 of the paper fixed a typo in the emb/unemb entry). Table 1 does not list the final LN; we give it the emb/unemb ε, since it is outside the blocks (`hptp/param_tables.py` does the same).

<details>
<summary><b>Derivation (App. D.5)</b></summary>

AdamW's step is $\eta\,m_t/(\sqrt{v_t}+\epsilon)$. If $\epsilon \gg \sqrt{v_t}$ the step becomes SGD-like and its size depends on the raw gradient; if $\epsilon\ll\sqrt{v_t}$ it is the sign-like step all the derivations above assume. Keeping ε at a fixed *ratio* to $\sqrt{v_t}$ across sizes keeps this behavior the same.

Gradient sizes per entry:
- **Inside a block**, the gradient of a hidden weight is (backward signal) × (input). Under µP the backward signal per coordinate is $\Theta(1/N)$ (from the $1/m_N$ output multiplier), and the branch multiplier adds $L^{-\alpha}$. So $m_t, \sqrt{v_t} = \Theta(L^{-\alpha}N^{-1})$ (Eq. 36).
- **Embedding and unembedding** have no branch multiplier: $\Theta(N^{-1})$ (Eq. 37).

Hence $\epsilon_\ell = \epsilon_0 L^{-\alpha}N^{-1}$ in blocks and $\epsilon_0N^{-1}$ outside. Biases and LN gains inside a block get the same $L^{-\alpha}$ factor from the branch multiplier.

**Does it matter here?** With $\epsilon_\text{base} = 10^{-16}$, ε is far below $\sqrt{v_t}$ for every group at our sizes, so the scaling is almost inert. The paper says as much (footnote 3: a small enough ε suffices) and shows in App. E (Fig. 8) that the rule widens the range of $\epsilon_\text{base}$ that works. We implement it anyway, for fidelity.
</details>

### 2.8 Summary: what each desideratum forced

| desideratum | forces | on |
|---|---|---|
| 1 stable init | $\alpha\ge 1/2$; hidden init var $\sigma^2/m_N$ | residual multiplier, hidden init |
| 2 $\Theta(1)$ logits | unemb forward $\times m_N^{-1}$; attention $1/d_\text{head}$ | output, attention |
| 3 maximal update per block | hidden LR $\eta\,m_N^{-1}m_L^{\alpha-1}$; bias and block-LN LR $\eta\,m_L^{\alpha-1}$; $\alpha\le1$ | per-group LR |
| 4 complete feature learning | $\alpha = 1$ | residual multiplier |
| 5 stable as $L\to\infty$ | 3 must hold for *every* group, not just weights | the LN/bias fix |
| (AdamW details) | WD $\lambda\,m_N$; ε $\propto$ gradient size | optimizer |

## 3. The parameterization table (paper Table 1)

$m_N = N/N_\text{base}$, $m_L = L/L_\text{base}$; "hidden" = every linear layer inside the blocks. CompleteP is the last column with $\alpha = 1$.

| group | SP | µP | $\alpha\in\{0.5, 1\}$ |
|---|---|---|---|
| Embedding init var | $\sigma^2$ | $\sigma^2$ | $\sigma^2$ |
| Embedding LR | $\eta$ | $\eta$ | $\eta$ |
| Block (pre-)LN LR | $\eta$ | $\eta$ | $\eta\,m_L^{\alpha-1}$ |
| Hidden weight init var | $\sigma^2$ | $\sigma^2/m_N$ | $\sigma^2/m_N$ |
| Hidden weight LR | $\eta$ | $\eta/m_N$ | $\eta\,m_N^{-1}m_L^{\alpha-1}$ |
| Hidden bias LR | $\eta$ | $\eta$ | $\eta\,m_L^{\alpha-1}$ |
| Hidden weight decay | $\lambda$ | $\lambda\,m_N$ | $\lambda\,m_N$ |
| MHA residual | $X + \mathrm{MHA}(\mathrm{LN}(X))$ | $X + \mathrm{MHA}(\mathrm{LN}(X))$ | $X + m_L^{-\alpha}\,\mathrm{MHA}(\mathrm{LN}(X))$ |
| MLP residual | $Z + \mathrm{MLP}(\mathrm{LN}(Z))$ | $Z + \mathrm{MLP}(\mathrm{LN}(Z))$ | $Z + m_L^{-\alpha}\,\mathrm{MLP}(\mathrm{LN}(Z))$ |
| Final LN LR | $\eta$ | $\eta$ | $\eta$ |
| Unembedding init var | $\sigma^2$ | $\sigma^2$ | $\sigma^2$ |
| Unembedding LR | $\eta$ | $\eta$ | $\eta$ |
| Unembedding forward | $x_L W^\top$ | $x_L W^\top/m_N$ | $x_L W^\top/m_N$ |
| AdamW ε, residual blocks | $\epsilon$ | $\epsilon/m_N$ | $\epsilon\,m_N^{-1}m_L^{-\alpha}$ |
| AdamW ε, emb and unemb | $\epsilon$ | $\epsilon/m_N$ | $\epsilon/m_N$ |

Here $\sigma, \eta, \lambda, \epsilon$ are the base values. Table 1 also lists LN "init var $\sigma^2$"; in practice LN gains start at 1 and biases at 0 (§4). Attention uses $q\cdot k/d_\text{head}$ in every column.

**Ladder A view ($m_N = 1$).** In the depth ladder every width factor is 1, and the three schemes differ in only three places:

| | SP/µP | $\alpha = 0.5$ | CompleteP |
|---|---|---|---|
| residual multiplier | $1$ | $m_L^{-1/2}$ | $m_L^{-1}$ |
| LR of hidden weights, hidden biases, block LN | $\eta$ | $\eta\,m_L^{-1/2}$ | $\eta$ |
| ε in blocks | $\epsilon$ | $\epsilon\,m_L^{-1/2}$ | $\epsilon\,m_L^{-1}$ |

With $\epsilon = 10^{-16}$ the last row is nearly inert, so **in Ladder A, CompleteP is SP/µP plus a $1/m_L$ on each residual branch, and nothing else.** Everything in Fig. 3 comes from that one factor.

**Ladder B view ($N/L$ fixed, so $m_N = m_L = m$).** Here all three schemes differ everywhere. SP: no multipliers, every LR $\eta$, every init variance $\sigma^2$, $\lambda$ unscaled. µP: hidden variance $\sigma^2/m$, hidden LR $\eta/m$, unembedding forward $/m$, hidden WD $\lambda m$, ε$/m$. CompleteP: µP plus residual multiplier $m^{-1}$ and block ε $\epsilon/m^2$; its LN and bias LRs stay at $\eta$.

## 4. Baseline audit: SP and µP in the paper, in the authors' code, and in ours

A failure to transfer only means something if the baseline is exactly the paper's. This table (plan Section 2) compares the paper, the authors' minimal code (EleutherAI/nanoGPT-mup, branch `completep`: `model.py`, `train.py`, and the three `completep_examples/coord_check_shakespeare_char/*/run.sh` scripts), and our implementation.

| item | paper | authors' code | ours | why |
|---|---|---|---|---|
| What "SP/µP" in the depth ladder runs | the µP column at $m_N = 1$ ("SP ≡ µP at $m_N=1$") | `sp_and_mup/run.sh` runs the **µP code path** (`--mup_enabled=True --mup_width_multiplier=1.0 --depth_alpha_enabled=False`) | µP code path with $m_N = 1$ | paper and code agree |
| Attention scale | "$Q^\top K/N$ for all parameterizations" (fixed $d_\text{head}$; read as $1/d_\text{head}$) | $1/d_\text{head}$ under µP; $1/\sqrt{d_\text{head}}$ only in the non-µP "SP" path, which no paper depth run uses | $1/d_\text{head}$ for all schemes | needed for SP ≡ µP |
| SP out-proj init | $\sigma_\text{base}$ (no depth factor) | the non-µP path uses GPT-2's $\sigma/\sqrt{2L}$; the µP path does not | $\sigma_\text{base}$ | the paper's SP column |
| The code's non-µP "SP" | (none) | GPT-2/nanoGPT SP ($1/\sqrt{d_\text{head}}$, $\sigma/\sqrt{2L}$ out-proj); **not** equal to µP at $m_N=1$, not used in any paper depth run | tabled ("SP-GPT2" arm, may be added later) | would test whether the baseline is a strawman |
| µP hidden WD | $\lambda\,m_N$ | the µP-only branch leaves WD at $\lambda$; the CompleteP branch uses $\lambda\,m_N$ | $\lambda\,m_N$ | the paper; the code's inconsistency only matters in Ladder B |
| WD coverage | Table 1 lists hidden only | embeddings decayed; LN and biases not | hidden $\lambda(\cdot m_N)$; emb and unemb $\lambda$; none on LN or biases | follow the code where the paper is silent |
| LN init | Table 1 says "init var $\sigma^2$" | gain 1, bias 0 (never re-initialized) | gain 1, bias 0 | the code; the Table 1 entry is not literal |
| Final-LN LR, ε, WD | Table 1 (v2-v4): LR $\eta$; ε not listed; App. D.3 Eq. 25 still says $\Theta(L^{\alpha-1})$ (left over from v1) | `ln_f` in its own group: `lr_scale = 1.0`, emb/unemb ε, WD 0 | LR $\eta$, emb/unemb ε, no WD | Table 1 and code agree (§2.4) |
| Tying / positions / activation | untied, ALiBi, ReLU² | tied, learned positions, GELU (minimal demo) | untied, ALiBi, ReLU² | paper |
| Biases | Table 1 has bias rows | `--bias=True` in the run scripts | biases in all hidden linears; LN with bias | both |
| Grad clipping | never mentioned in v1-v4, except as a topic needing more theory (App. D.1) | `train.py` default `grad_clip = 1.0` (global norm); all three coord-check scripts pass 1.0 | default none, grad norm logged; decided by the smoke test and Della pilot, and if used, used for **all** schemes | clipping changes AdamW's effective LR early in training |
| Adam ε | $10^{-16}$ | default $10^{-12}$ | $10^{-16}$ with Table 1 scaling | paper |
| Output multiplier | logits $\cdot\, m_N^{-1}$ | multiplies post-`ln_f` activations, and only when targets are given | applied always, including eval | avoids the code's train/eval mismatch |
| $\alpha = 0.5$ | needs the LN/bias LR fix (App. B) | the `depth_alpha_05` run applies $m_L^{\alpha-1}$ to LN and biases | same | matches "$\alpha = 0.5$ (Table 1)" |

Notes:
- **Ladder A's SP/µP** is µP at $m_N = 1$ with no depth control. That is the paper's baseline and what the authors' code runs.
- **Ladder B's SP** uses $\sigma = 0.02$ for every weight at every width, one global $\eta$, no output multiplier and unscaled $\lambda$. That is this paper's SP, and it matches GPT-2's constant-0.02 init. It differs from Suite 1's SP (LeCun / fan-in init); the blog should say which SP each suite uses.
- **Automated checks** (plan Section 2): `tests/test_param_tables.py` checks every parameter's init std, LR, ε, WD and multiplier against `hptp/param_tables.py` on a grid of $(m_N, m_L)$, and against an independent re-implementation of the authors' formulas with each deviation above asserted explicitly. `tests/test_equivalence.py` checks that at $m_N = m_L = 1$ all four schemes give bit-identical losses over 3 AdamW steps (CPU, float64). The Fig. 7 replica checks the same thing empirically.

## 5. What we replicate: figure spec

**Order (agreed 2026-11-27): Fig. 2 first, then Fig. 3.** Fig. 2 changes only depth: every run sees the same 300M tokens, in the same 1144 steps of 128 sequences, with no weight decay. That is the setting the theory speaks to (the paper says its parameterizations are grounded in theories derived under a fixed token count). Fig. 3 changes depth and, at the same time, the token count, the batch size, the number of steps and $\lambda$, using empirical scaling rules that the theory does not cover (App. D.1 lists batch size, schedule and training length as open). If transfer fails in Fig. 2 we have a parameterization problem. If it holds in Fig. 2 but fails in Fig. 3, the extra knobs are the suspects. §6.2 explains those knobs.

### 5.1 Fig. 2: depth-wise transfer at a fixed 300M tokens (first target)

Two rows of four panels. **Top:** validation loss vs $\eta$, one curve per depth, for SP/µP, $\alpha = 0.5$ and CompleteP; the fourth panel is the loss at the $L_\text{base}$-optimal $\eta$ vs $L$. **Bottom:** the same with $\sigma_\text{init}$ on the x-axis at fixed $\eta$; the fourth panel is the loss at the $L_\text{base}$-optimal $\sigma$ vs $L$.

| item | paper (Fig. 2, Sec. 3-4, Table 4) | ours |
|---|---|---|
| Model | pre-LN, untied, ALiBi, ReLU² (MLP $4N$), $d_\text{head}=64$, biases, $N = 256$ | same |
| Depths | $L\in\{2,4,8,16,32,64,128\}$ | same |
| Tokens | 300M per run for every depth (Table 4: $1144 \times 128 \times 2048 = 299.9$M) | same |
| Tokens per parameter | not stated; it follows from the fixed 300M: 11.0 at $L=2$ down to 2.4 at $L=128$ | same |
| Batch | 128 sequences of 2048 (262,144 tokens) per step, fixed | same; gradient accumulation only to fit memory |
| Steps | 1144 | same |
| Schedule | Sec. 3, all experiments: linear warmup over $\min(10\%\text{ of steps}, 375\text{M tokens})$ = 114 steps (30M tokens), then linear decay to 0 | same |
| Optimizer | AdamW, $\beta=(0.9,0.95)$, $\epsilon = 10^{-16}$ with Table 1 scaling | same |
| Weight decay | $\lambda = 0$ (Table 4) | 0 for every group |
| Grad clipping | not stated | none (§7, item 12) |
| Top row | $\sigma = 0.02$; $\eta$ grid read off the figure: $2^{-10},\dots,2^{-5}$, one octave apart (6 points) | $2^{-11},\dots,2^{-4}$ (8 points) |
| Bottom row | $\eta = 2^{-8}$ (Table 4 "2E-08"); $\sigma$ grid read off the figure: $2^{-10},\dots,2^{-2}$, one octave apart (9 points) | same |
| What $\sigma$ sets | $\sigma_\text{base}$ in Table 1: embedding, every hidden weight (variance $\sigma^2/m_N$, here $m_N=1$) and the unembedding | same |
| y-axis | SlimPajama validation loss | FineWeb-Edu validation loss on the fixed 20M-token split |
| Seeds | not stated | seed 0 on both full grids; seeds 1-2 at the 3 best $\eta$ per (scheme, $L$) planned (F2seeds, deferred) |
| Right panels | $\eta^*(L_\text{base}=2) = 2^{-8}$; $\sigma^*(2)\approx 2^{-6}$ by eye | our own $\eta^*(2)$, $\sigma^*(2)$ (grid argmin; single seed for now) |

**What the paper's Fig. 2 shows** (read off the figure).
- *SP/µP:* the minimum sits at $2^{-8}$ for $L = 2$ and drifts to about $2^{-9}$ by $L = 128$. At $\eta = 2^{-8}$, loss improves with depth up to about $L = 16$-$32$ and then gets worse.
- *$\alpha = 0.5$:* the minimum moves right with depth, to $2^{-7}$ and then $2^{-6}$-$2^{-5}$. The deepest curves are flat or still falling at the grid's right edge, which is why we extend the grid to $2^{-4}$.
- *CompleteP:* concentric curves with the minimum near $2^{-8}$ at every depth, and loss falling monotonically with $L$ at $\eta = 2^{-8}$.
- *Bottom row:* the same pattern for $\sigma$. CompleteP's optimum stays near $2^{-6}$-$2^{-5}$; SP/µP and $\alpha=0.5$ get noisy or drift at large $L$.

**Free extras from the same runs.** Figs. 9 and 10 (training loss vs step at $\eta = 2^{-8}$ and $2^{-6}$ for $L\in\{2, 8, 32, 128\}$) come from the top-row runs if we log training loss every step. App. F uses them to show $\alpha = 0.5$'s "crossing" curves. Our E1 ($\eta^*(L)$) and E2 (per-block rows) apply to Fig. 2 as well.

### 5.2 Fig. 3: learning-rate transfer across depth at 20 TPP (second target)

Four panels: (1) SP/µP, (2) $\alpha = 0.5$, (3) CompleteP, each showing validation loss vs $\eta_\text{base}$ with one curve per depth; (4) loss at the $L_\text{base}$-optimal $\eta$ vs $L$, one line per scheme.

| item | paper (Fig. 3, Table 4, App. G) | ours |
|---|---|---|
| Model | pre-LN, untied, ALiBi, ReLU² (MLP $4N$), $d_\text{head}=64$, biases | same |
| Width, init | $N = 256$, $\sigma_\text{base} = 0.02$ | same |
| Depths | $L\in\{2,4,8,16,32,64,128\}$ | same; $L = 128$ gets a reduced $\eta$ window |
| Data, tokenizer, seq | SlimPajama, GPT-2 tokenizer, 2048 | **FineWeb-Edu** (llm.c GPT-2 token shards of the 100B sample), GPT-2 tokenizer, 2048 |
| Tokens | 20 TPP (on total params, inferred from Table 5) | 20 × $P_\text{total}$ |
| Batch | Eq. 46: $B = \max(32,\ 0.7857\,F^{0.1527} - 306.8)$ sequences, $F$ = training FLOPs, rounded to a multiple of 8 | same, with $F$ counted the paper's way (§6.2) |
| Schedule | warmup $\min(10\%\text{ of steps}, 375\text{M tokens})$, then linear decay to 0 | same |
| Optimizer | AdamW, $\beta=(0.9,0.95)$, $\epsilon = 10^{-16}$ (scaled by Table 1) | same |
| Weight decay | $\lambda_\text{base}$ from $\tau_\text{EMA} = 0.1407$, recomputed per run | $\lambda_\text{base}$ from our own $\tau^* = 0.178$ (tuned at $L = 2$ in AT0, §6.3), recomputed per run (§2.6) |
| $\eta$ grid | not stated; axis ticks span about $2^{-9}$ to $2^{-5}$ | $2^{-11},\dots,2^{-4}$, one octave apart, every scheme at $L\le 64$; $L=128$: 4 values per scheme (bracket rule: recipe §7a.6) |
| y-axis | SlimPajama validation loss | FineWeb-Edu validation loss on a fixed 20M-token split |
| Seeds | not stated | seed 0 only; seeds 1-2 at the 3 $\eta$ around each (scheme, $L$)'s best are deferred (A2) |
| Panel 4 | loss at $\eta^*(L_\text{base}=2)$ vs $L$ | same; $\eta^*(L_\text{base})$ is shared, since all schemes are identical at $L=2$ |

**What to look for.** CompleteP's curves should be roughly concentric with minima at the same $\eta$, and panel 4 should show CompleteP's loss falling steadily with depth while the others fall less or turn up. The paper notes that 20 TPP makes all curves flatter than the fixed-token Fig. 2 (Finding 3), so the differences in optimum location may be small. Panel 4 and our $\eta^*(L)$ (E1) are where we expect the clearest signal.

### 5.3 Coordinate checks

**Decided (2026-11-27): each ladder gets coordinate checks on exactly the models it trains, with that ladder's own settings.** For the Fig. 2 ladder that means $\sigma = 0.02$, $B = 128$, $\lambda = 0$. For Ladder A it means Fig. 3's settings: $\sigma = 0.02$, the Eq. 46 batch for each depth, and $\lambda$ from $\tau_\text{EMA}$. Two layers:

**(a) A short gate before each ladder's sweep** (A0 for Ladder A, F2A0 for Fig. 2, B0 for Ladder B). These are 10-step runs at $\eta = \eta_\text{base}$ (the paper's $2^{-8}$ until we have our own $\eta^*(L_\text{base})$), 3 schemes, 3 seeds, at constant LR, with the ladder's batch size, $\sigma = 0.02$, weight decay and clipping (F2A0: $B = 128$, $\lambda = 0$, no clipping; A0: the Eq. 46 batch at each depth, $\lambda$ from $\tau_\text{EMA}$, clip 1.0). Constant LR is the one departure from the ladder's settings: ten steps into a warmup of 100+ steps the LR is still tiny, so nothing would move. Depths run past the trained range ($L$ up to 256) because these runs are cheap. Each gate takes minutes per run and catches parameterization bugs before we spend hundreds of GPU-hours. Implemented in `hptp/coordcheck.py`.

**(a′) The same machinery, tested first at toy size in the smoke test** (suggested 2026-11-27). Two sweeps on the Mac, 10 steps each, $\sigma = 0.02$, batch 16 × 128 tokens, 2 seeds, at $\eta = 2^{-8}$ and at a larger $\eta = 2^{-5}$ (larger steps separate the schemes faster):
- *depth sweep* (`smoke_cdepth`): $N = 64$, $L\in\{2,\dots,128\}$, SP/µP, $\alpha = 0.5$, CompleteP;
- *width sweep* (`smoke_cwidth`): $L = 4$, $N\in\{32,\dots,512\}$, SP, µP, CompleteP.
Expected: in depth, SP/µP grows with $L$ while the other two stay flat; in width, SP's logits and stream changes grow with $N$ while µP and CompleteP stay flat. If these fail at toy size, the instrumentation is wrong, and we learn it in an hour instead of on Della. One check at $L = 128$ took about 3 minutes on the Mac.

**(b) Coordinate logging inside every main run** (decided 2026-11-27; implemented in `hptp/coordlog.py` and `hptp/train.py`). At steps $0, 1, 2, 4, 8, \dots$ and at every 5% of training, run one extra forward pass on a fixed probe batch (4 validation sequences, first 256 tokens) and log the quantities below. Changes are measured against the model at initialization, which is rebuilt from the seed, so this also works after a resume. The cost is negligible, and it gives the coordinate behavior along the real training trajectory, warmup and decay included, for every point in Figs. 2 and 3.

| quantity | why |
|---|---|
| $\mathrm{RMS}(h_L^t - h_L^0)$ and $\mathrm{RMS}(h_L^t)$, residual stream before the final LN | Fig. 7's quantity, per coordinate |
| per block: $L\cdot\mathrm{RMS}\big(m_L^{-\alpha}(\mathcal F_\ell^t - \mathcal F_\ell^0)\big)$ | desideratum 3: should collapse across $L$ |
| logits: RMS and RMS of change | desideratum 2 (matters once width changes) |
| attention logits: RMS and max, per layer | the $1/d_\text{head}$ scale, and attention-logit growth |
| per param group: RMS of the AdamW step divided by that group's LR, and global grad norm before clipping | checks the "AdamW normalizes" assumption and the ε regime |

The gate (a) additionally measures two things that need extra forward passes and are too costly every few steps. One is desideratum 3 in its exact form (§2.3): block $\ell$'s own update applied to a fixed input. The other is the laziness ratio (Eq. 4) via a JVP (E2).

**Why Fig. 7's exact $\eta$ doesn't matter.** A coordinate check is a scaling test, not a performance test. It asks how $\|h_L^t - h_L^1\|$ grows with $L$ when every depth uses the $\eta$ its parameterization prescribes from one $\eta_\text{base}$. The derivations in §2 predict the exponent of that growth (flat, $\sqrt L$, or $L$), and the exponent does not depend on which $\eta_\text{base}$ we pick, as long as it is neither so small that nothing moves in 10 steps nor so large that every depth diverges. A large $\eta$ just makes the separation visible in fewer steps, which is probably why the paper used one. So your framing is exactly right: fix $\eta_\text{base}$ at the small model, let the scheme prescribe $\eta$ at depth, and check both the coordinates and the loss there. The only reason to match Fig. 7's $\eta$ would be to reproduce its y-axis numbers, and we don't need that.

**Axes and units.** For Ladder A and Fig. 2 the x-axis is $L$ at $N = 256$; we plot both Fig. 7's Frobenius norm and the per-coordinate RMS. For Ladder B, $N$ and $L$ move together ($N = 64m$, $L = 2m$), so we plot against $m$ with ticks labelled $(N, L)$ and $P_\text{total}$ on a top axis. Ladder B must use RMS: the raw Frobenius norm grows like $\sqrt N$ for trivial reasons.

### 5.4 Our extra figures

- **E1. $\eta^*(L)$ (with intervals over seeds once seeds are run).** For each scheme and depth, $\eta^*(L)$ is the grid point with the lowest loss (seed-averaged when there are seeds): no curve fitting (decided 2026-11-28; a parabola through the best three points was dropped because loss-vs-$\eta$ curves are lopsided, rising slowly on the left and steeply on the right, which biases a symmetric fit; A3 uses parabola vertices only to choose which $\eta$ to run at $L = 128$, never as the reported $\eta^*$). Resolution is therefore one octave. Plot $\log_2\eta^*$ vs $\log_2 L$ with a bootstrap interval over seeds (how often the best grid point moves when the seeds are resampled), and report the slope per scheme. Prediction: slope ≈ 0 for CompleteP, positive for $\alpha = 0.5$ (clearly so in Fig. 2), slightly negative for SP/µP in Fig. 2. At 20 TPP the drifts may be smaller (Finding 3).
- **E2. Per-block laziness rows** (gate runs). One row of panels per scheme:
  - *Per-block share of the update.* Desideratum 3 in its exact form: block $\ell$'s own one-step change on a fixed input, times $L$, against relative depth $\ell/L$, one curve per $L$. The curves should collapse for $\alpha\in\{0.5,1\}$ and rise with $L$ for SP/µP.
  - *Laziness ratio (Eq. 4) in the real model.* One AdamW step on a single mid-depth block's parameters, true change of $h^{\ell+1}$ vs its linearization (a JVP at init), plotted against $L$. §2.5 predicts log-log slope 0 for CompleteP and $-1/2$ for $\alpha = 0.5$. This is Fig. 6's measurement moved from the width-1 toy to our transformer.
- **E3. Coordinates along training** (from 5.3b). Fig. 7-style plots at 10%, 50% and 100% of training.

## 6. Our experiment setup

A **run** is one model, defined by (ladder, scheme, size, $\eta$, $\sigma$, seed). It trains once from scratch and logs a final validation loss, training curves, in-run coordinate statistics (§5.3b) and checkpoints (§6.5). Every point in a loss-vs-$\eta$ panel is one run. The "loss at the $L_\text{base}$-optimal $\eta$" panel reuses the run at $\eta^*(L_\text{base})$ at each depth, so $\eta$ is swept at every depth.

### 6.0 Order of work (agreed 2026-11-27)

Nothing is skipped. Steps 1 and 3 run on the Mac; everything else runs on Della. The FineWeb-Edu download (step 4) can run while the smoke test is in progress. On Della, the Fig. 2 sweep phases can overlap with the Ladder A gate (A0) once F2-η seed 0 is in.

1. **CPU unit tests** (seconds; plan 5.1): parameterization table, base-model equivalence of all schemes, ALiBi kernel, grad accumulation, bit-exact resume, data order, Eq. 46 and $\lambda(\tau)$.
2. **Smoke test, now on one Della GPU** (decided 2026-11-27, so the Mac stays free; `slurm/smoke.slurm`, under an hour expected; plan 5.2). It comes before the pilot and before A0, and also exercises the real Slurm, CUDA, bf16 and compiled-attention paths. It checks that the whole pipeline runs end to end at toy size ($N = 64$, TinyStories tokenized with the GPT-2 tokenizer, sequences of 128-256 tokens), not any science:
   - *done 2026-11-26 (old code):* the Fig. 3-style mini ladder (`smoke`: $L\in\{2,4,8\}$, 3 schemes, 3 $\eta$, 2M tokens, $\tau$-based $\lambda$) with and without clip = 1.0, plus a coordinate check to $L = 128$. Grad-clip comparison, part 1: clipping changed the final loss by at most 0.07 nats and moved no optimum, even though it fired on 50-90% of steps at small $\eta$ (see §7);
   - *to run with the current code:* `smoke` again, `smoke_f2` (Fig. 2-style mini ladder: fixed tokens and batch, $\lambda = 0$, no clipping; $L\in\{2,4,8,16\}$, 4 $\eta$, plus a 2-value $\sigma$ row), `smoke_cdepth` and `smoke_cwidth` (§5.3a′); no snapshots;
   - every run goes through the same `run_line` entry point the array jobs use, then `collect_results.py`; plots are drawn on the Mac from the copied results;
   - it passes if every stage runs, the curves look sane, the coordinate sweeps show the expected trends, coordinate logs are written, and the per-block rows (E2) come out.
3. **Dual code audit** against the paper, Table 1 and this note (done 2026-11-27, fixes applied, §7 item 16). Then the first commit and the push to the public GitHub repo.
4. **Della setup** (manual mode): SSH connection, then one new folder `/scratch/gpfs/JWPILLOW/shaunak/hptp_primer/` (the lab's member folder is named `shaunak`, not the NetID) holding the repo clone, a Python venv, data, runs, results and every cache (`slurm/della_env.sh`); copy the TinyStories tokens for the smoke test; download llm.c's GPT-2-tokenized FineWeb-Edu shards (5.8 GB) and check them. Then the smoke test (step 2) on Della.
5. **Della pilot** (plan 5.4): throughput and memory per depth, one forced requeue/resume, grad-clip comparison part 2 (Ladder A settings), and the clipping decision for Fig. 3.
6. **Fig. 2 ladder (F2):** F2A0 gate → F2-η (seed 0) → F2-seeds → look at the results together → F2-σ.
7. **Ladder A (Fig. 3):** AT0 (τ tuning) + A0 gate → A1 + AT1 → A3 (A2 seeds deferred; §6.3, recipe §7a).
8. **Ladder B.**

### 6.1 Ladder F2: Fig. 2 replica ($N = 256$, 300M tokens, $B = 128$, 1144 steps, $\lambda = 0$)

| $L$ | non-emb | $P_\text{total}$ | TPP | A100-h / run* | MIG-h / run | GPU |
|---|---|---|---|---|---|---|
| 2 | 1.6M | 27.3M | 11.0 | 0.13 | 0.9 | MIG |
| 4 | 3.2M | 28.9M | 10.4 | 0.15 | 1.1 | MIG |
| 8 | 6.3M | 32.1M | 9.4 | 0.19 | 1.3 | MIG |
| 16 | 12.6M | 38.4M | 7.8 | 0.28 | 2.0 | MIG |
| 32 | 25.3M | 51.0M | 5.9 | 0.46 | 3.2 | MIG |
| 64 | 50.5M | 76.3M | 3.9 | 0.81 | 5.7 | MIG or gpu40 |
| 128 | 101.1M | 126.8M | 2.4 | 1.51 | 10.6 | gpu40 |

\*At 60 TFLOP/s effective on an A100 and hardware FLOPs per token $\approx 6P_\text{non-emb} + 6VN + 6TNL$ (unembedding matmul; the embedding gather is nearly free; causal attention computes about half the score matrix). Replaced by measured numbers after the pilot. $V = 50257$, $T = 2048$.

| phase | what | runs | A100-h |
|---|---|---|---|
| F2-A0 | coordinate gate (§5.3a): 3 schemes × $L\in\{2,\dots,256\}$ × 3 seeds, 10 steps, $B = 128$, $\eta = 2^{-8}$, $\lambda = 0$ | 72 short | ~3 |
| F2-η | top row: $\eta\in\{2^{-11},\dots,2^{-4}\}$ (8 values) × 7 depths × 3 schemes, seed 0; $L = 2$ shared | 8 + 3·6·8 = 152 | ~83 |
| F2-seeds | seeds 1-2 at the 3 best $\eta$ per (scheme, $L$) of the $\eta$ row | 114 | ~62 |
| F2-σ | bottom row: $\sigma\in\{2^{-10},\dots,2^{-2}\}$ (9 values) at $\eta = 2^{-8}$, seed 0 | 9 + 3·6·9 = 171 | ~93 |
| total | | ~509 | **~240** |

With the paper's 6-value $\eta$ grid, F2-η drops to 114 runs and ~62 A100-h.

**Paired comparisons (seeds).** A "seed" fixes two random things: which initial weights the model starts from, and in which order it sees the training sequences. We use the same seed for every run in a sweep, so that, say, the $\eta = 2^{-8}$ run and the $\eta = 2^{-7}$ run at $L = 16$ start from identical weights and read identical batches in an identical order. The only thing that differs between them is $\eta$. When we then compare their losses, the difference is due to $\eta$ and not to one run having drawn luckier data or a luckier init. Statisticians call this "common random numbers"; it is the same idea as a paired $t$-test. It makes the location of each minimum more precise for the same compute, and it does not bias anything: the extra seeds (1 and 2) then measure how much the whole curve moves when the random draws change, which is what the error bars report. At $m_N = 1$ the initial weights are also identical across schemes (Table 1's init depends on $m_N$ only), so SP/µP, $\alpha = 0.5$ and CompleteP are paired too. The paper does not say how it seeds its runs, so this is a choice it leaves open, not a deviation. Our code already works this way: the data order depends only on the seed (`hptp/data.py`), and so does the init.

### 6.2 How Fig. 3 sets tokens, batch size, steps and weight decay

Fig. 3 trains each depth "compute-optimally" in the sense of the scaling-law literature. Four rules set everything except $\eta$ and $\sigma$.

**1. Tokens: 20 per parameter (Hoffmann et al. 2022, "Chinchilla").** Model the final loss as a function of parameters $P$ and tokens $D$:

$$
\mathcal L(P, D) \approx E + \frac{A}{P^{a}} + \frac{B'}{D^{b}},\qquad C \approx 6PD .
$$

At fixed compute $C$, substitute $D = C/(6P)$ and set $\partial\mathcal L/\partial P = 0$:

$$
aA\,P^{-a-1} = bB'\Big(\tfrac{C}{6}\Big)^{-b}P^{\,b-1}
\;\Rightarrow\; P^*\propto C^{\,b/(a+b)},\qquad D^*\propto C^{\,a/(a+b)} .
$$

Chinchilla found $a\approx b$, so $P^*$ and $D^*$ both grow roughly like $\sqrt C$ and their ratio is nearly constant: about 20 tokens per parameter. So "20 TPP" means each model gets the amount of data that is compute-optimal for its size. For Ladder A, $P_\text{total}$ grows from 27M to 127M with depth, so $D$ grows from 0.55B to 2.54B tokens. Compare Fig. 2, where every depth gets 300M tokens and the deep models are trained at 2-4 TPP, far below compute-optimal.

**2. Batch size: near the critical batch size (McCandlish et al. 2018; Kaplan et al. 2020).**

*In plain words first.* Each step, the optimizer estimates the true gradient from a batch of examples. A small batch gives a noisy estimate, so each step makes a little progress and many steps are needed. A bigger batch gives a cleaner estimate and more progress per step, but every extra example costs compute. While the noise is large compared with the signal, doubling the batch roughly doubles the progress per step: you finish in half the steps for the same total data, which is free speed. Once the estimate is already clean, doubling the batch barely helps: you pay for twice the data and get almost no extra progress. The **critical batch size** is where one regime turns into the other. Training at about that batch size uses data and steps efficiently at the same time. And because the gradient signal shrinks as the model gets better, a better (larger, longer-trained) model has a larger critical batch. That is why the batch size in Fig. 3 grows with the training compute.

*The math.* Larger batches average away gradient noise, but only up to a point. For an optimizer step with batch $B$ and the best LR for that batch, the loss improvement per step behaves like

$$
\delta\mathcal L(B)\approx\frac{\delta\mathcal L_\text{max}}{1 + B_\text{noise}/B},\qquad B_\text{noise}\approx\frac{\operatorname{tr}\Sigma}{|G|^2},
$$

where $G$ is the true gradient and $\Sigma$ the per-example gradient covariance. Steps $S$ and examples $E = BS$ needed to reach a given loss then trade off as $(S/S_\text{min}-1)(E/E_\text{min}-1) = 1$. Below the **critical batch** $B_\text{crit} = E_\text{min}/S_\text{min}\approx B_\text{noise}$, doubling $B$ nearly halves the steps at no extra data cost. Above it, the steps stop shrinking and the extra data is wasted. As training reaches lower loss, the true gradient shrinks relative to the noise, so $B_\text{crit}$ grows: Kaplan et al. fit $B_\text{crit}\propto\mathcal L^{-1/\alpha_B}$ with $\alpha_B\approx 0.21$. Along the compute-optimal frontier the loss is itself a power law in compute, so $B_\text{crit}$ is a power law in compute too. Several groups fit that directly (the paper cites DeepSeek LLM and Porian et al. 2024). **Eq. 46 is the paper's own fit**, in sequences of 2048 tokens and with training FLOPs $F$:

$$
B = \operatorname{round}_8\Big(\max\big(32,\ 0.7857\,F^{0.1527} - 306.8\big)\Big).
$$

The offset and the floor at 32 mean it is not a pure power law: our small models all sit on the floor.

**How the paper counts $F$.** The paper says it uses a "very granular" FLOP count but doesn't publish it. Fitting all 25 rows of Table 5 gives, per training token,

$$
F/D \approx 6.00\,P_\text{non-emb} + 9.99\,VN + 12.1\,TNL ,
$$

within 0.3% of every row. That reads as: 6 FLOPs per non-embedding parameter (forward plus backward matmuls); $6VN$ for the unembedding plus $4VN$ for the embedding, treated as a matmul with no gradient flowing into its one-hot input; and $12TNL$ for attention (the $QK^\top$ and $AV$ products, $4TN$ per layer forward, times 3, with no saving for the causal mask). With this $F$, Eq. 46 reproduces all 25 batch sizes in Table 5. The first version of `hptp/flops.py` used $6P_\text{total} + 6TNL$, which overcounts the embedding and undercounts attention. For deep models that changes $B$:

| $L$ | tokens | $B$, paper's $F$ | $B$, first `flops.py` | steps (paper's $F$) | warmup steps | A100-h / run* |
|---|---|---|---|---|---|---|
| 2 | 0.546B | 32 | 32 | 8335 | 834 | 0.24 |
| 4 | 0.578B | 32 | 32 | 8817 | 882 | 0.29 |
| 8 | 0.641B | 32 | 32 | 9781 | 978 | 0.42 |
| 16 | 0.767B | 48 | 40 | 7807 | 781 | 0.72 |
| 32 | 1.020B | 88 | 80 | 5661 | 566 | 1.56 |
| 64 | 1.526B | 152 | 136 | 4901 | 490 | 4.11 |
| 128 | 2.536B | 232 | 216 | 5339 | 534 | 12.76 |

\*Hardware FLOPs as in §6.1. Cross-check: Table 5's $(N, L) = (256, 63)$ model has $F = 1.25\times10^{18}$, $B = 152$ and 4849 steps; our $L = 64$ gives $1.27\times10^{18}$, 152 and 4901. **Decided:** `hptp/flops.py` uses the paper's FLOP count for Eq. 46 (and $V = 50257$ rather than the padded 50304 for TPP), and the hardware count only for cost and MFU.

**3. Steps and schedule follow.** $n_\text{steps} = D/(B\,T)$ is not a free choice. Warmup is $\min(10\%, 375\text{M tokens})$; at our sizes the 375M cap never binds (10% of 2.54B is 254M), so it is always 10%. Then the LR decays linearly to 0, which the same group found works best for LLMs (Bergsma et al. 2025).

**4. Weight decay: fixed EMA timescale (Wang & Aitchison 2024).** With decoupled decay,

$$
W_{t+1} = (1-\eta\lambda)W_t - \eta u_t
\;\Rightarrow\;
W_t = (1-\eta\lambda)^tW_0 - \eta\sum_{s<t}(1-\eta\lambda)^{t-1-s}u_s ,
$$

so the weights are an exponential moving average of recent updates $u_s$, with a memory of $1/(\eta\lambda)$ steps. As a fraction of training that is $\tau_\text{EMA} = 1/(\eta\lambda n_\text{steps})$. Wang and Aitchison found the optimal $\tau_\text{EMA}$ roughly constant across model and dataset size, and the paper finds 0.1407 near-optimal for all schemes (Fig. 12). So $\lambda = 1/(0.1407\,\eta\,n_\text{steps})$ changes with depth through $n_\text{steps}$, and with $\eta$ along the sweep. (The paper notes the shortcoming that this ignores the LR schedule.)

**What this means for reading Fig. 3.** The parameterization theory (§2) fixes how per-step quantities scale with $N$ and $L$ at a fixed batch and a fixed number of steps. It says nothing about how the optimal $\eta$ should change when the batch, the number of steps or the data change. Empirically it does change: for Adam, $\eta^*$ tends to grow with batch size (up to about $B_\text{crit}$) and to shrink for longer training. In Ladder A these move with depth: $B$ goes from 32 to 232 sequences, steps from about 9.8k to 4.9k, tokens from 0.55B to 2.54B, and $\lambda$ with them. A flat $\eta^*(L)$ in Fig. 3 therefore means "depth transfer, plus these effects are small or cancel". The paper also finds that loss is less sensitive to $\eta$ at 20 TPP than at a fixed 300M tokens (Finding 3). That makes Fig. 3 the practically relevant test and Fig. 2 the cleaner one.

### 6.3 Ladder A: Fig. 3 replica ($N = 256$, $d_\text{head} = 64$)

With the paper's FLOP count for Eq. 46 (now in `hptp/flops.py`, tested against Table 5):

| $L$ | non-emb | $P_\text{total}$ | tokens (20 TPP) | $B$ (Eq. 46) | steps | warmup | A100-h / run* | GPU |
|---|---|---|---|---|---|---|---|---|
| 2 | 1.6M | 27.3M | 0.546B | 32 | 8335 | 834 | 0.24 | MIG |
| 4 | 3.2M | 28.9M | 0.578B | 32 | 8817 | 882 | 0.29 | MIG |
| 8 | 6.3M | 32.1M | 0.641B | 32 | 9781 | 978 | 0.42 | MIG |
| 16 | 12.6M | 38.4M | 0.767B | 48 | 7807 | 781 | 0.72 | MIG |
| 32 | 25.3M | 51.0M | 1.020B | 88 | 5661 | 566 | 1.56 | whole A100 |
| 64 | 50.5M | 76.3M | 1.526B | 152 | 4901 | 490 | 4.11 | whole A100 |
| 128 | 101.1M | 126.8M | 2.536B | 232 | 5339 | 534 | 12.76 | whole A100, no grad ckpt |

\*Hardware FLOPs at 60 TFLOP/s (§6.1). The plan's original table had $B$ = 40, 80, 136, 208 at $L$ = 16-128 from a different FLOP count.

**Plan agreed 2026-11-29** (full recipe: `notes/suite03_recipe.md` §7a; background: `notes/suite03_ladderA_primer.md`). It replaces the earlier phase table (A1 on a fixed $2^{-11}..2^{-5}$ grid, seeds in A2, $\tau_\text{EMA}$ fixed at 0.1407):

| phase | purpose | runs | GPU time |
|---|---|---|---|
| AT0 | tune $\tau_\text{EMA}$ at $L_\text{base} = 2$: $\tau\in 0.01\times10^{k/4}$, $k = 0..7$ (0.01 to 0.562) plus $\lambda = 0$, crossed with $\eta \in 2^{-11..-4}$ | 72 | ≈ 76 MIG-h |
| A0 | coordinate gate at Ladder A's settings ($\lambda$ from $\tau = 0.1$) | 72 short | a few A100-h |
| A1 | $\eta$ sweep, fixed grid $2^{-11..-4}$ (8 values), $L \le 64$, $\tau = \tau^* = 0.178$ from AT0 (2026-11-30), seed 0 | 128 | ≈ 187 MIG-h + 123 A100-h |
| AT1 | does $\tau^*$ transfer? $\tau \in \{0.056, 0.1, 0.178, 0.316, 0.562\}$ × 3 schemes × $L\in\{16, 32\}$ at $\eta^*(L_\text{base}) = 2^{-7}$ | 30 | ≈ 59 MIG-h + 19 A100-h |
| A3 | $L = 128$: $\eta^*(L_\text{base})$ plus a bracket around the extrapolated $\eta^*$ (rule: recipe §7a.6, 2026-12-01) | 12 | ≈ 153 A100-h |
| A2 | seeds 1-2 (**deferred**) | – | – |

Every run also logs the gradient noise scale $B_\text{simple}$ (McCandlish et al. 2018), to check on our data whether Eq. 46's batches sit near the critical batch.

If a minimum lands on the edge of the grid, we add a point and rerun that (scheme, $L$).

### 6.4 Ladder B: fixed $N/L = 32$ (base $(64, 2)$, $d_\text{head} = 32$; SP, µP, CompleteP)

Here width and depth grow together ($m_N = m_L$), so all three schemes differ (§3, Ladder B view). $B$ and steps will be recomputed with the corrected FLOP count.

| $(N, L)$ | (64,2) | (96,3) | (128,4) | (192,6) | (256,8) | (384,12) | (512,16) |
|---|---|---|---|---|---|---|---|
| $P_\text{total}$ | 6.5M | 10.0M | 13.7M | 22.0M | 32.1M | 59.9M | 102.0M |
| tokens | 0.13B | 0.20B | 0.27B | 0.44B | 0.64B | 1.20B | 2.04B |
| A100-h / run | 0.03 | 0.06 | 0.11 | 0.30 | 0.65 | 2.3 | 6.7 |
| GPU | MIG | MIG | MIG | MIG | MIG | gpu40 | gpu40 |

- **B0:** coordinate gate (§5.3a), RMS units, possibly one or two rungs past (512, 16).
- **B1:** 7-$\eta$ sweep up to (384, 12), seed 0.
- **B2:** seeds 1-2 at the 3 best $\eta$ per rung up to (384, 12).
- **B3:** the (512, 16) rung at 3-4 $\eta$ per scheme, seed 0.

Each doubling of $N$ and $L$ multiplies non-embedding params by 8 and FLOPs by about 64 at 20 TPP, which is why the ladder stops near 100M params.

**Ladder B discussion (2026-12-01, not yet decided in full).**
- **Token budget: 20 TPP, like the paper** (user's choice). A fixed-token version (like Fig. 2) was considered and set aside. Known side effect: with the GPT-2 vocabulary the small rungs are embedding-dominated (98% of params at (64, 2), 51% at (512, 16)), so tokens per non-embedding parameter fall from about 1300 to 40 along the ladder.
- **Bigger models wanted.** The paper's Ladder-B-like runs reach $P_\text{non-emb}$ of 50M, 300M and 1.5B. The user wants "hero" runs up to about 300M non-embedding params (around (768, 24) or (1024, 32) at $N/L = 32$). These need costing at 20 TPP before deciding (FLOPs grow about 64× per doubling of both $N$ and $L$).
- **Open items before code:** (1) wire $\tau$ for B phases (they currently fall back to RunConfig's default 0.1407; plan: reuse $\tau^* = 0.178$, which AT1 showed transfers across depth at $N = 256$); (2) widen the $\eta$ grid for SP, whose $\eta^*$ should fall roughly as $1/N$ (about 3 octaves over $N$ 64→512): $2^{-12}..2^{-4}$ plus the edge rule; (3) measure throughput and micro-batch per rung (an mbprobe-style run) instead of the old estimated-hours GPU rule; (4) B0 gate in RMS units, plotted against width as well as depth; (5) optional $\alpha = 1/2$ as a fourth scheme (about +33% runs); (6) clip 1.0 and Eq. 46 batch as in Ladder A; seeds deferred.

### 6.5 Checkpoints and storage (decided 2026-11-27)

The paper says nothing about checkpoints. Every run keeps a rolling resume checkpoint (full state, overwritten every 30 min, deleted when the run finishes). Beyond that:
- **No saved models at all** (no final weights, no intermediate snapshots). The questions here (loss vs $\eta$ across depth, coordinate behaviour) are answered by the logged losses and the in-run coordinate statistics (§5.3b). A run is fully determined by its config, seed and git commit, so any model we want later (for the blog or for analysis) is retrained: at most about 1.5 A100-hours for a Fig. 2 run, equal to the original up to normal GPU numerical noise.
- **Data:** FineWeb-Edu already tokenized with GPT-2 by Karpathy's llm.c (28 training shards spread over the set plus the validation shard: 2.8B tokens, 5.8 GB, enough for the largest run's 2.54B). Every file is checked (header, token range, exact decode/re-encode round trip with our tokenizer) before use. Details: `notes/suite03_recipe.md` §5.
- **Where:** `/scratch/gpfs/JWPILLOW/shaunak/hptp_primer/`, inside the lab's shared 5 TiB group space (480 GiB used on 2026-11-27, per `checkquota`). Expected use: about 12 GB (environment 5.7 GB, data 5.8 GB) plus temporary resume checkpoints of running jobs (≤ ~20 GB at the busiest), i.e. well under 1% of the group's space. Full recipe: `notes/suite03_recipe.md`.

### 6.6 Budget

At 60 TFLOP/s, with hardware FLOP counts: F2 ≈ 240 A100-h (8-value $\eta$ grid), Ladder A ≈ 420, Ladder B ≈ 200 (trimmed), pilot ≈ 10. Total ≈ 870 against Suite 3's ~600 plus the 300 reserve. Ladder B is last and is the natural cut if the pilot measures lower throughput.

## 7. Decisions, open questions and paper inconsistencies

**Open.**

1. **Della scratch space:** checked 2026-11-27 (group 480 GiB of 5 TiB); ours about 12 GB plus temporary checkpoints (§6.5).
2. **Fig. 3 clipping, final call: decided 2026-11-29.** Clip = 1.0 for every scheme in Ladders A and B (`FIG3_CLIP` in `make_configs.py`), as in the authors' code. The planned pilot clip phase was never run; we accept the depth-dependent firing noted in item 12 and log the clipped fraction in every run.

**Decided 2026-11-27.**

3. **Order of work:** dual code audit → push → Della setup → smoke test on Della → pilot → Fig. 2 ladder → Fig. 3 ladder (A) → Ladder B (§6.0).
4. **Fig. 2 $\eta$ grid:** 8 values, $2^{-11}$ to $2^{-4}$ (plots can be cropped to the paper's range later).
5. **Fig. 2 $\sigma$ row:** after looking at the $\eta$ results.
6. **Fig. 2 seeds:** seed 0 on the full grids; seeds 1-2 at the 3 best $\eta$ per (scheme, $L$), giving error bars on $\eta^*(L)$ and on the loss-vs-depth panel. Whether the σ row also gets extra seeds is decided when we look at it.
7. **Joint $(\eta, \sigma)$ tuning: not now.** Fig. 2 takes two 1-D slices through the $(\eta,\sigma)$ plane, each through the other's base value, as Tensor Programs V did. That tests the claim as stated: "tune each HP at the small model, keep it at the big one". A full 2-D grid ($8\times 9 = 72$ runs per scheme and depth instead of 17) would find the joint optimum and catch interactions, e.g. a deep model that wants a smaller $\sigma$ *and* a larger $\eta$. It costs about 4× more. If the two slices disagree in an interesting way, a small $3\times 3$ grid around the optimum at two depths is a cheap follow-up.
8. **Paired seeds:** data order and init depend only on the seed (§6.1; already how the code works).
9. **Checkpoints:** resume checkpoints only (deleted when each run finishes); no saved models (§6.5).
10. **FLOP count for Eq. 46:** the paper's convention, reconstructed from Table 5 (§6.2). Done in `hptp/flops.py`, with a test against six Table 5 rows.
11. **Coordinate checks:** each ladder's own settings (constant LR in the 10-step gates), toy-size depth and width sweeps in the smoke test, and logging in every main run (§5.3). Fig. 7's exact $\eta$ is not needed. RMS units whenever the width changes.
12. **Clipping plan.** Fig. 2: none, as close to the theory as possible. Fig. 3: clipping for every scheme, as is common practice (GPT-3, Llama and nanoGPT clip at 1.0; nanochat does not clip), decided without a separate test (item 2). Part 1 of the comparison (smoke test, $N = 64$): clip = 1.0 changed final losses by at most 0.07 nats and moved no optimum, although it fired on 50-90% of steps at small $\eta$. That fits how Adam works: Adam divides by a running estimate of the gradient's size, so scaling every gradient by the same factor changes nothing (for small ε). Clipping only matters through how much the scaling factor varies from step to step, e.g. when it tames a spike. One thing to watch in Fig. 3: the global gradient norm grows with the number of parameters, so clipping can fire more often in deeper models, which is a depth-dependent effect. Every run logs the fraction of clipped steps, so we can see it.
13. **No "without bias and LN scaling" column.** Our $\alpha = 0.5$ always uses Table 1's LN and bias LR $\eta\,m_L^{-1/2}$ (`param_tables.py`, `depth=True`). For CompleteP the fix is $m_L^0 = 1$, a no-op. §2.4 explains the failure it prevents.
14. **Numerical precision (nanochat as the template).** fp32 stored weights, gradients and AdamW states; bf16 matmuls (autocast on CUDA); logits upcast to fp32 for the loss. This is nanochat's recipe, with one deliberate difference: our residual stream and LayerNorms stay in fp32, while nanochat's run in bf16. bf16 rounds each addition to about 1/512 of the stream's size, and under CompleteP each block adds about 1/L of it (1/128 at $L = 128$), so a bf16 stream could blur the very depth effect we measure. nanochat (20-32 layers, no $1/L$ multiplier) does not face this. Our embeddings are also stored in fp32 (nanochat: bf16, to save memory we do not need).
15. **Attention kernel: FlexAttention.** PyTorch's FlexAttention lets us add the ALiBi bias inside a fused, FlashAttention-style kernel that `torch.compile` generates, with no extra dependency. It is the standard PyTorch way to run attention variants like ALiBi. The usual alternatives are worse fits here: PyTorch's built-in SDPA with an explicit bias matrix falls back to slower kernels and stores the bias in bf16; FlashAttention-2 supports ALiBi natively and may be somewhat faster, but needs a compiled package matched to Della's CUDA and PyTorch versions; FlashAttention-3 targets H100s, not Della's A100s. Uncompiled calls (coordinate gates, smoke runs) now use a separately compiled FlexAttention instead of PyTorch's slow reference path. The Della pilot measures throughput; if attention dominates the time at large depth, FlashAttention-2 is the fallback to consider.
16. **Code audit (dual, 2026-11-27):** 41 spec items checked by two independent auditors with independent float64 references; 251 tests. One violation (final validation loss on 10M instead of 20M tokens) and minor issues (follow-up selection at the shared base, a Slurm signal race, $HOME writes on Della, plot pooling, fp32 grad-norm accumulator, global RNG use in the probe), all fixed with regression tests. Not verifiable without a GPU: the CUDA paths (bf16 autocast, compile, fused AdamW, compiled FlexAttention); the smoke test on Della and the pilot cover them. Report: `.audit/20261127-2002/REPORT.md`.

17. **Ladder A plan (2026-11-29):**
    - $\tau_\text{EMA}$ is tuned at $L_\text{base}$ (AT0), and its transfer is tested at $L \in \{16, 32\}$ (AT1). It is not tuned separately per scheme: at $L = 2$ the schemes are the same network, and per-scheme tuning at depth would be tuning at the large model.
    - Revised the same day: AT0's $\tau$ grid is quarter decades from 0.01 to 0.562, and both AT0 and A1 use the fixed $\eta$ grid $2^{-11..-4}$ (8 values; AT0 72 runs with the $\lambda = 0$ column, A1 128 runs). AT0 is kept and sets $\tau^*$ for A1; A0 uses $\tau = 0.1$; $\tau$ ties within 0.01 nats go to the value closest to 0.1. Batch, steps and warmup in AT0 and A0 are the Fig. 3 ones (Eq. 46), since the best $\tau$ depends on the training length.
    - Seed 0 only; A2 is deferred.
    - $L = 128$ runs at 3-4 $\eta$ per scheme (4 each under the bracket rule agreed 2026-12-01, recipe §7a.6).
    - Every run logs the gradient noise scale.
    - The whole-A100 throttle is 12.

    Recipe: `notes/suite03_recipe.md` §7a.

**Paper inconsistencies, resolved.**

18. **Final-LN LR = $\eta_\text{base}$ in every scheme.** App. D.3 Eq. 25 is left over from arXiv v1. Table 1 (v2-v4), the derivation, Eq. 22 and the authors' code all give $\eta_\text{base}$ (§2.4).
19. **Desideratum 2 means $\tfrac{1}{\sqrt N}\|\Delta_{\theta^\ell}h^{\ell+1}\|_2 = \Theta(1/L)$.** The printed squared norm, the squared ratio before it, and "$\eta = \Theta(L^{1-\alpha})$" after it are slips that persist through v1-v4 (§2.3).
20. **Grad clipping in the paper:** never stated in v1-v4. The authors' minimal code clips the global norm at 1.0.

## 8. Check your understanding

1. In Ladder A ($m_N = 1$, $\epsilon = 10^{-16}$), what is the only operative difference between CompleteP and SP/µP? Why does CompleteP's hidden LR carry no depth factor while $\alpha = 0.5$'s shrinks like $m_L^{-1/2}$?
2. The $\alpha = 0.5$ prescriptions in the earlier literature corrected only the weight LRs, and became unstable with depth in a pre-LN transformer (Fig. 7, column 2). Count how much the biases move the final residual stream in that setup. Why does the same omission do nothing to CompleteP?
3. In a pre-LN network at init, show that $\tfrac1N\|h^L\|^2$ grows like $L^{1-2\alpha}$. For SP/µP, the final LN keeps the logits finite anyway. What then goes wrong with depth, and why is Fig. 7 still informative for SP/µP?
4. Use Eq. 6 to compute how much smaller the nonlinear part of a block's update is, relative to its linear part, at $L = 128$ than at $L = 2$, for $\alpha = 0.5$ and for $\alpha = 1$. In words, what kind of model does a 128-layer $\alpha = 0.5$ network approach?
5. With PyTorch's AdamW (decay per step $= \eta_\text{group}\lambda_\text{group}$), compute the per-step decay of a hidden weight under CompleteP and under $\alpha = 0.5$ as functions of $m_N$ and $m_L$. Why is $\lambda\cdot m_N$ the width rule, and why is there no depth rule? Along the Fig. 3 x-axis, is $\lambda$ held fixed?
6. Fig. 3 panel 4 plots loss at $\eta^*(L_\text{base})$. If CompleteP's loss falls with depth in panel 4 but its $\eta^*(L)$ drifts by an octave in E1, has it "transferred"? Conversely, if SP/µP's minima barely move at 20 TPP (as in our laptop run) but its panel-4 loss stops improving with depth, what does that tell you?
7. In Fig. 2 every depth gets 300M tokens; in Fig. 3 every depth gets 20 tokens per parameter. Using the Chinchilla argument in §6.2, which setup is harder on deep models, and how could that bias the "loss at $\eta^*(L_\text{base})$ vs $L$" panel?
8. Ladder A's batch grows from 32 to 232 sequences with depth. Using the gradient-noise picture in §6.2, why might the optimal $\eta$ move with depth in Fig. 3 even if the parameterization were perfect? Which of our runs isolates depth from that effect?
