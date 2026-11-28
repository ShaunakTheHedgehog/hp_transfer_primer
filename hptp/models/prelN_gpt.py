"""Pre-LN decoder-only transformer as in Dey et al. 2025 (CompleteP), Sec. 3.

Untied embeddings, ALiBi (no position embedding), ReLU^2 MLP with 4N hidden units, biases in every
hidden Linear, LayerNorm with gain and bias, fixed head dimension d_head (heads = N / d_head), attention
logits Q K^T / d_head for every scheme. All width/depth multipliers come from hptp.param_tables.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from hptp import param_tables as pt

try:  # FlexAttention (CUDA fast path)
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    _HAS_FLEX = True
except Exception:  # pragma: no cover
    _HAS_FLEX = False


@dataclass
class ModelConfig:
    n_embd: int                 # N
    n_layer: int                # L
    scheme: str = "completep"
    d_head: int = 64
    n_base: int = 256
    l_base: int = 2
    vocab_size: int = 50304     # GPT-2 50257 padded to a multiple of 64
    seq_len: int = 2048
    sigma: float = 0.02         # sigma_base
    attn_impl: str = "sdpa"     # "flex" (CUDA) or "sdpa" (any device, explicit ALiBi bias)

    @property
    def m_N(self) -> float:
        return self.n_embd / self.n_base

    @property
    def m_L(self) -> float:
        return self.n_layer / self.l_base

    @property
    def n_head(self) -> int:
        assert self.n_embd % self.d_head == 0, "N must be a multiple of d_head"
        return self.n_embd // self.d_head

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- ALiBi
def alibi_slopes(n_head: int) -> torch.Tensor:
    """Slopes from Press et al. (ALiBi), including the recipe for head counts that are not powers of 2."""
    def pow2(n):
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        return [start * (start ** i) for i in range(n)]
    if math.log2(n_head).is_integer():
        s = pow2(n_head)
    else:
        c = 2 ** math.floor(math.log2(n_head))
        s = pow2(c) + pow2(2 * c)[0::2][: n_head - c]
    return torch.tensor(s, dtype=torch.float32)


def alibi_bias(n_head: int, T: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """(1, H, T, T) additive bias: -slope * (i - j) for j <= i, -inf above the diagonal."""
    slopes = alibi_slopes(n_head).to(device)
    pos = torch.arange(T, device=device)
    rel = (pos[None, :] - pos[:, None]).float()            # j - i  (<= 0 on/below diagonal)
    bias = slopes[:, None, None] * rel[None]
    bias = bias.masked_fill(rel[None] > 0, float("-inf"))
    return bias[None].to(dtype)


_FLEX_CACHE = {}
_FLEX_COMPILED = None


def _flex_fn():
    """flex_attention needs torch.compile to run its fused kernel. Inside a compiled model (training) the raw
    function is traced and fused anyway; called eagerly (coordinate gates, uncompiled smoke runs) we use a
    separately compiled copy, otherwise PyTorch falls back to a slow unfused reference implementation."""
    global _FLEX_COMPILED
    if torch.compiler.is_compiling():
        return flex_attention
    if _FLEX_COMPILED is None:
        _FLEX_COMPILED = torch.compile(flex_attention, dynamic=False)
    return _FLEX_COMPILED


def _flex_attn(q, k, v, slopes, scale):
    T = q.shape[-2]
    key = (T, q.device)
    if key not in _FLEX_CACHE:
        def causal(b, h, qi, ki):
            return qi >= ki
        _FLEX_CACHE[key] = create_block_mask(causal, None, None, T, T, device=q.device)
    block_mask = _FLEX_CACHE[key]
    # one score_mod per (head count, device), reused by every block and call: a fresh closure per call would make
    # the compiled kernel re-check (and possibly recompile) its guards for every layer
    skey = ("score_mod", slopes.shape[0], q.device)
    if skey not in _FLEX_CACHE:
        sl = slopes.detach().clone()

        def score_mod(score, b, h, qi, ki):
            return score + sl[h] * (ki - qi)
        _FLEX_CACHE[skey] = score_mod
    score_mod = _FLEX_CACHE[skey]
    fn = _flex_fn() if q.is_cuda else flex_attention      # CPU: eager reference (tests only)
    return fn(q, k, v, score_mod=score_mod, block_mask=block_mask, scale=scale)


# ---------------------------------------------------------------- blocks
class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, resid_mult: float):
        super().__init__()
        N = cfg.n_embd
        self.n_head, self.d_head = cfg.n_head, cfg.d_head
        self.resid_mult = resid_mult
        self.attn_impl = cfg.attn_impl
        self.ln_1 = nn.LayerNorm(N)
        self.qkv = nn.Linear(N, 3 * N)
        self.proj = nn.Linear(N, N)
        self.ln_2 = nn.LayerNorm(N)
        self.fc1 = nn.Linear(N, 4 * N)
        self.fc2 = nn.Linear(4 * N, N)
        self.register_buffer("slopes", alibi_slopes(self.n_head), persistent=False)

    def attention(self, x, bias, record=None):
        B, T, N = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_head, self.d_head).permute(2, 0, 3, 1, 4)
        scale = 1.0 / self.d_head                             # muP attention scale, all schemes
        if record is not None:                                # diagnostics only: q.k/d_head before ALiBi and mask
            s = (q.float() @ k.float().transpose(-2, -1)) * scale
            causal = torch.ones(T, T, dtype=torch.bool, device=s.device).tril()
            s = s[..., causal]
            record["attn_logit_rms"].append(s.pow(2).mean().sqrt().item())
            record["attn_logit_max"].append(s.abs().max().item())
        if self.attn_impl == "flex":
            y = _flex_attn(q, k, v, self.slopes, scale)
        elif self.attn_impl == "math":                        # explicit softmax: supports forward-mode AD (JVP)
            att = (q @ k.transpose(-2, -1)) * scale + bias[..., :T, :T].to(q.dtype)
            y = att.softmax(-1) @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[..., :T, :T].to(q.dtype), scale=scale)
        return self.proj(y.transpose(1, 2).reshape(B, T, N))

    def forward(self, x, bias=None, record=None):
        a = self.attention(self.ln_1(x), bias, record)
        x = x + self.resid_mult * a
        m = self.fc2(F.relu(self.fc1(self.ln_2(x))).square())
        x = x + self.resid_mult * m
        if record is not None:                                # branch outputs before the m_L^-alpha multiplier
            record["attn"].append(a.detach().float())
            record["mlp"].append(m.detach().float())
        return x


class PreLNGPT(nn.Module):
    def __init__(self, cfg: ModelConfig, seed: int | None = None):
        super().__init__()
        self.cfg = cfg
        mult = pt.forward_multipliers(cfg.scheme, cfg.m_N, cfg.m_L)
        self.resid_mult = mult["residual"]
        self.unemb_mult = mult["unemb"]
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg, self.resid_mult) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.unemb = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.attn_impl != "flex":
            self.register_buffer("alibi", alibi_bias(cfg.n_head, cfg.seq_len), persistent=False)
        else:
            self.alibi = None
        self.grad_ckpt = False        # activation checkpointing per block (memory for very deep models)
        self.reset_parameters(seed)

    # ---- parameter groups (names used by the optimizer and the tests)
    def param_group_of(self, name: str) -> str:
        if name.startswith("wte."):
            return "emb"
        if name.startswith("unemb."):
            return "unemb"
        if name.startswith("ln_f."):
            return "lnf"
        assert name.startswith("blocks."), name
        leaf = name.split(".", 2)[2]                 # e.g. "qkv.weight", "ln_1.bias"
        if leaf.startswith("ln_"):
            return "block_ln"
        return "hidden_w" if leaf.endswith("weight") else "hidden_b"

    def named_groups(self):
        groups = {g: [] for g in pt.GROUPS}
        for n, p in self.named_parameters():
            groups[self.param_group_of(n)].append((n, p))
        return groups

    @torch.no_grad()
    def reset_parameters(self, seed: int | None = None):
        """Init from Table 1. Draws use one generator in a fixed parameter order, so models that differ only
        in scheme (at equal std) get identical weights."""
        cfg = self.cfg
        gs = pt.group_settings(cfg.scheme, cfg.m_N, cfg.m_L, sigma=cfg.sigma, eta=1.0, eps=1.0, lam=0.0)
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)
        for n, p in self.named_parameters():
            g = self.param_group_of(n)
            if g in ("emb", "hidden_w", "unemb"):
                w = torch.randn(p.shape, generator=gen) * gs[g]["init_std"]
                p.copy_(w.to(p.device, p.dtype))
            elif g in ("block_ln", "lnf"):
                p.fill_(1.0 if n.endswith("weight") else 0.0)
            else:  # hidden biases
                p.zero_()

    def init_std_of(self, name: str):
        cfg = self.cfg
        gs = pt.group_settings(cfg.scheme, cfg.m_N, cfg.m_L, sigma=cfg.sigma, eta=1.0, eps=1.0, lam=0.0)
        return gs[self.param_group_of(name)]["init_std"]

    # ---- forward
    def forward(self, idx, targets=None, return_hidden=False, record=None):
        """`record`: optional dict of lists (keys attn, mlp, attn_logit_rms, attn_logit_max) that each block
        fills with diagnostics; used by hptp.coordlog under no_grad, never during training."""
        T = idx.shape[1]
        assert T <= self.cfg.seq_len
        h = self.wte(idx)
        bias = self.alibi
        for b in self.blocks:
            if self.grad_ckpt and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(b, h, bias, use_reentrant=False)
            else:
                h = b(h, bias, record)
        z = self.ln_f(h) * self.unemb_mult       # same as scaling the logits (no unemb bias); train and eval
        logits = self.unemb(z)
        out = [logits]
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1))
            out.append(loss)
        if return_hidden:
            out.append(h)
        return out[0] if len(out) == 1 else tuple(out)

    # ---- sizes
    def n_params(self, non_embedding=False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.wte.weight.numel() + self.unemb.weight.numel()
        return n


def param_count(N: int, L: int, vocab: int = 50304) -> dict:
    """Closed form, matches PreLNGPT.n_params: per block 12N^2 + 13N, emb+unemb 2VN, final LN 2N."""
    non_emb = L * (12 * N * N + 13 * N) + 2 * N
    return dict(non_emb=non_emb, total=non_emb + 2 * vocab * N)
