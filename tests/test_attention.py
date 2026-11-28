"""ALiBi: slopes, bias tensor, and FlexAttention (CUDA path) == SDPA with explicit bias (CPU path)."""
import math

import pytest
import torch

from hptp.models.prelN_gpt import _HAS_FLEX, _flex_attn, alibi_bias, alibi_slopes


def test_slopes_power_of_two():
    assert torch.allclose(alibi_slopes(8), torch.tensor([2.0 ** -(i + 1) for i in range(8)]))
    assert torch.allclose(alibi_slopes(4), torch.tensor([2.0 ** -(2 * (i + 1)) for i in range(4)]))


def test_slopes_non_power_of_two():
    s = alibi_slopes(6)                     # Press et al.: slopes(4) + every other of slopes(8), first 2
    expect = [2.0 ** -(2 * (i + 1)) for i in range(4)] + [2.0 ** -1, 2.0 ** -3]
    assert torch.allclose(s, torch.tensor(expect))
    assert len(alibi_slopes(12)) == 12 and len(alibi_slopes(3)) == 3


def test_bias_tensor():
    b = alibi_bias(2, 5)[0]
    sl = alibi_slopes(2)
    for h in range(2):
        for i in range(5):
            for j in range(5):
                if j > i:
                    assert b[h, i, j] == float("-inf")
                else:
                    assert b[h, i, j].item() == pytest.approx(-sl[h].item() * (i - j))


@pytest.mark.skipif(not _HAS_FLEX, reason="no flex attention")
def test_flex_matches_sdpa_cpu():
    torch.manual_seed(0)
    B, H, T, D = 2, 4, 32, 16
    q, k, v = (torch.randn(B, H, T, D) for _ in range(3))
    slopes = alibi_slopes(H)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=alibi_bias(H, T), scale=1 / D)
    try:
        out = _flex_attn(q, k, v, slopes, 1 / D)
    except Exception as e:  # flex may need a GPU on some builds
        pytest.skip(f"flex attention unavailable on CPU: {e}")
    assert torch.allclose(out, ref, atol=1e-5)
