"""Single source of truth for the parameterizations we compare.

Table 1 of Dey et al. 2025 ("Don't be lazy: CompleteP enables compute-efficient deep transformers",
arXiv 2505.01618 v4), stored as exponents of the width multiplier m_N = N / N_base and the depth
multiplier m_L = L / L_base. Model code, optimizer code, unit tests and the blog table all read this file.

    quantity = base_value * m_N ** a * m_L ** b

Groups ("hidden" = every Linear inside the residual blocks):
    emb        token embedding weight
    block_ln   LayerNorm gains/biases inside residual blocks (pre-LN)
    hidden_w   qkv, attention out-proj, fc1, fc2 weights
    hidden_b   biases of those Linears
    lnf        final LayerNorm (before the unembedding)
    unemb      unembedding weight

Deviations from the literal table that are intentional (see notes/suite03_completep.md, Sec. 2):
  * LayerNorm gain init is 1 and LN bias / Linear biases init 0 (as in the authors' code); Table 1's
    "Pre-LN Init. Var. sigma^2" is not applied literally.
  * Weight decay where Table 1 is silent: emb and unemb decay with lambda_base, LN and biases never decay
    (as in the authors' code). Hidden weights follow Table 1 (lambda * m_N under muP / alpha).
  * The final LN uses the emb/unemb Adam epsilon (it is not inside a residual block).
"""
from __future__ import annotations

from dataclasses import dataclass

GROUPS = ("emb", "block_ln", "hidden_w", "hidden_b", "lnf", "unemb")
SCHEMES = ("sp", "mup", "alpha05", "completep")

# Paper defaults (Sec. 3 and App. G.1)
PAPER_DEFAULTS = dict(
    n_base=256, l_base=2, d_head=64, sigma_base=0.02, eta_base=2.0 ** -8, eps_base=1e-16,
    betas=(0.9, 0.95), tau_ema=0.1407, seq_len=2048, tpp=20,
)


@dataclass(frozen=True)
class Scheme:
    name: str
    alpha: float        # residual branch multiplier m_L^-alpha (0 = no depth control)
    width_mup: bool     # muP width rules (init, LR, eps, WD, output multiplier)
    depth: bool         # depth corrections to LN / bias / hidden LR and block eps
    label: str


SCHEME_SPECS = {
    "sp":        Scheme("sp", 0.0, False, False, "SP"),
    "mup":       Scheme("mup", 0.0, True, False, "µP"),
    "alpha05":   Scheme("alpha05", 0.5, True, True, "α = 0.5"),
    "completep": Scheme("completep", 1.0, True, True, "CompleteP (α = 1)"),
}


def exponents(scheme: str) -> dict:
    """Return {quantity: {group: (a, b)}} with quantity = base * m_N**a * m_L**b.

    Quantities: init_std (std, not variance), lr, eps, wd. Forward multipliers are separate
    (see forward_exponents). Groups not listed for a quantity do not use it (e.g. LN init, LN wd).
    """
    s = SCHEME_SPECS[scheme]
    a = s.alpha
    w = 1.0 if s.width_mup else 0.0          # switch for width exponents
    d = 1.0 if s.depth else 0.0              # switch for depth exponents
    return {
        # Table 1 rows "Init. Var.": variance sigma^2 * m_N^-1  ->  std exponent -1/2
        "init_std": {
            "emb": (0.0, 0.0),
            "hidden_w": (-0.5 * w, 0.0),
            "unemb": (0.0, 0.0),
        },
        "lr": {
            "emb": (0.0, 0.0),
            "block_ln": (0.0, d * (a - 1.0)),
            "hidden_w": (-1.0 * w, d * (a - 1.0)),
            "hidden_b": (0.0, d * (a - 1.0)),
            "lnf": (0.0, 0.0),
            "unemb": (0.0, 0.0),
        },
        "eps": {
            "emb": (-1.0 * w, 0.0),
            "block_ln": (-1.0 * w, -d * a),
            "hidden_w": (-1.0 * w, -d * a),
            "hidden_b": (-1.0 * w, -d * a),
            "lnf": (-1.0 * w, 0.0),
            "unemb": (-1.0 * w, 0.0),
        },
        "wd": {
            "emb": (0.0, 0.0),
            "hidden_w": (1.0 * w, 0.0),
            "unemb": (0.0, 0.0),
            "block_ln": None,   # never decayed
            "hidden_b": None,
            "lnf": None,
        },
    }


def forward_exponents(scheme: str) -> dict:
    """Forward multipliers: residual branch m_L^-alpha (only with depth control), unemb m_N^-1 (muP)."""
    s = SCHEME_SPECS[scheme]
    return {
        "residual": (0.0, -s.alpha if s.depth else 0.0),
        "unemb": (-1.0 if s.width_mup else 0.0, 0.0),
    }


def _val(base: float, ab, m_N: float, m_L: float) -> float:
    a, b = ab
    return base * (m_N ** a) * (m_L ** b)


def group_settings(scheme: str, m_N: float, m_L: float, *, sigma: float, eta: float,
                   eps: float, lam: float) -> dict:
    """Concrete per-group settings for one model.

    Returns {group: dict(init_std, lr, eps, wd)}; init_std is None for LN / bias groups (gain 1, bias 0),
    wd is 0.0 for groups that are never decayed.
    """
    ex = exponents(scheme)
    out = {}
    for g in GROUPS:
        istd = ex["init_std"].get(g)
        wd = ex["wd"].get(g)
        out[g] = dict(
            init_std=None if istd is None else _val(sigma, istd, m_N, m_L),
            lr=_val(eta, ex["lr"][g], m_N, m_L),
            eps=_val(eps, ex["eps"][g], m_N, m_L),
            wd=0.0 if wd is None else _val(lam, wd, m_N, m_L),
        )
    return out


def forward_multipliers(scheme: str, m_N: float, m_L: float) -> dict:
    fe = forward_exponents(scheme)
    return {k: _val(1.0, v, m_N, m_L) for k, v in fe.items()}


def lambda_from_tau(tau_ema: float | None, eta_base: float, n_steps: int) -> float:
    """App. G.1: tau_EMA = 1 / (eta_base * lambda_base * n_steps)  ->  lambda_base."""
    if tau_ema is None or tau_ema <= 0:
        return 0.0
    return 1.0 / (tau_ema * eta_base * n_steps)


# ---------------------------------------------------------------- rendering for notes / blog
def _fmt(base: str, ab, *, var=False) -> str:
    a, b = ab
    if var:
        a, b = 2 * a, 2 * b
    s = base
    if a:
        s += f"·m_N^{a:g}"
    if b:
        s += f"·m_L^{b:g}"
    return s


def render_markdown() -> str:
    """Markdown version of Table 1 generated from the exponents above (alpha05 and completep shown)."""
    cols = ["sp", "mup", "alpha05", "completep"]
    rows = []
    ex = {c: exponents(c) for c in cols}
    fx = {c: forward_exponents(c) for c in cols}
    def row(label, f):
        rows.append("| " + label + " | " + " | ".join(f(c) for c in cols) + " |")
    row("Emb init var", lambda c: _fmt("σ²", ex[c]["init_std"]["emb"], var=True))
    row("Hidden W init var", lambda c: _fmt("σ²", ex[c]["init_std"]["hidden_w"], var=True))
    row("Unemb init var", lambda c: _fmt("σ²", ex[c]["init_std"]["unemb"], var=True))
    for g, lab in [("emb", "Emb LR"), ("block_ln", "Block-LN LR"), ("hidden_w", "Hidden W LR"),
                   ("hidden_b", "Hidden bias LR"), ("lnf", "Final-LN LR"), ("unemb", "Unemb LR")]:
        row(lab, lambda c, g=g: _fmt("η", ex[c]["lr"][g]))
    row("Hidden W WD", lambda c: _fmt("λ", ex[c]["wd"]["hidden_w"]))
    row("Residual multiplier", lambda c: _fmt("1", fx[c]["residual"]))
    row("Unemb forward multiplier", lambda c: _fmt("1", fx[c]["unemb"]))
    row("Adam ε (blocks)", lambda c: _fmt("ε", ex[c]["eps"]["hidden_w"]))
    row("Adam ε (emb, unemb, final LN)", lambda c: _fmt("ε", ex[c]["eps"]["emb"]))
    head = "| | " + " | ".join(SCHEME_SPECS[c].label for c in cols) + " |\n|---" + "|---" * len(cols) + "|"
    return head + "\n" + "\n".join(rows)


if __name__ == "__main__":
    print(render_markdown())
