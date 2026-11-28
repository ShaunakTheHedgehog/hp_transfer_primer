"""Run sizing: parameter counts, training FLOPs, Eq. 46 batch size, LR schedule.

Two FLOP counts, for two different jobs:

* paper_flops_per_token: the convention behind Dey et al. 2025's Table 5 and Eq. 46. Fitting all 25 rows of
  Table 5 gives, per training token and within 0.3% of every row,
      F/D = 6 P_non-emb + 10 V N + 12 T N L
  i.e. 6 per non-embedding weight (forward + backward matmuls), 6VN for the unembedding plus 4VN for the
  embedding counted as a matmul whose one-hot input gets no gradient, and 12TNL for attention (QK^T and AV,
  4TN per layer forward, x3, no causal discount). With this F, Eq. 46 reproduces all 25 Table 5 batch sizes.
  V is the real GPT-2 vocabulary (50257), not our padded embedding size. Used for Eq. 46 only.

* hw_flops_per_token: what an A100 actually computes, for cost estimates and MFU:
      6 P_non-emb + 6 V_pad N + 6 T N L
  (unembedding matmul at the padded size; the embedding gather is nearly free; causal attention kernels
  skip about half of the score matrix).

Tokens per parameter (TPP) are counted on P_total with the real vocabulary, as in Table 5.
"""
from __future__ import annotations

import math

from hptp.models.prelN_gpt import param_count

GPT2_VOCAB = 50257


def _true_vocab(vocab: int) -> int:
    """Padded GPT-2 vocab (50304) -> 50257; small test vocabularies are used as they are."""
    return min(vocab, GPT2_VOCAB)


def paper_flops_per_token(N: int, L: int, T: int = 2048, vocab: int = 50304) -> float:
    V = _true_vocab(vocab)
    return 6.0 * param_count(N, L, V)["non_emb"] + 10.0 * V * N + 12.0 * T * N * L


def hw_flops_per_token(N: int, L: int, T: int = 2048, vocab: int = 50304) -> float:
    return 6.0 * param_count(N, L, vocab)["non_emb"] + 6.0 * vocab * N + 6.0 * T * N * L


# backwards-compatible name: the hardware count (MFU, cost)
flops_per_token = hw_flops_per_token


def batch_size_eq46(train_flops: float) -> int:
    """Dey et al. 2025, Eq. 46: B = max(32, 0.7857 F^0.1527 - 306.8), rounded to the nearest multiple of 8.
    `train_flops` must be counted the paper's way (paper_flops_per_token * tokens)."""
    b = max(32.0, 0.7857 * train_flops ** 0.1527 - 306.8)
    return int(max(32, 8 * round(b / 8)))


def run_size(N: int, L: int, *, tpp: float = 20.0, T: int = 2048, vocab: int = 50304,
             tokens: int | None = None, batch_size: int | None = None) -> dict:
    """Tokens (20 TPP on total params unless `tokens` is given), Eq. 46 batch, steps, FLOPs.

    train_flops = paper-convention FLOPs (what Eq. 46 is fit to); hw_flops = hardware FLOPs (cost, MFU)."""
    pc = param_count(N, L, _true_vocab(vocab))
    D = int(tokens) if tokens is not None else int(round(tpp * pc["total"]))
    F = paper_flops_per_token(N, L, T, vocab) * D
    B = batch_size if batch_size is not None else batch_size_eq46(F)
    steps = max(1, math.ceil(D / (B * T)))
    done = steps * B * T
    return dict(P_total=pc["total"], P_non_emb=pc["non_emb"], tokens=done, tokens_target=D,
                train_flops=paper_flops_per_token(N, L, T, vocab) * done,
                hw_flops=hw_flops_per_token(N, L, T, vocab) * done,
                batch_size=B, steps=steps, tpp=done / pc["total"])


def warmup_steps(steps: int, tokens_per_step: int, frac: float = 0.1, max_tokens: float = 375e6) -> int:
    """Sec. 3: linear warmup over min(10% of steps, 375M tokens)."""
    return max(1, min(int(round(frac * steps)), int(max_tokens // tokens_per_step)))


def lr_factor(t: int, steps: int, warm: int) -> float:
    """Linear warmup to 1 over `warm` steps, then linear decay to 0 at `steps` (t is 0-based)."""
    if t < warm:
        return (t + 1) / warm
    return max(0.0, (steps - t) / max(1, steps - warm))
