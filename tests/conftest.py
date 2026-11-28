import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "suites", "s3_completep")))

from hptp.data import write_shards  # noqa: E402
from hptp.models.prelN_gpt import ModelConfig  # noqa: E402

VOCAB = 256


@pytest.fixture
def tiny_cfg():
    """Small model config: base width 32, base depth 2, d_head 16, vocab 256, seq 32."""
    def make(scheme="completep", N=32, L=2, **kw):
        d = dict(n_embd=N, n_layer=L, scheme=scheme, d_head=16, n_base=32, l_base=2, vocab_size=VOCAB,
                 seq_len=32, sigma=0.02, attn_impl="sdpa")
        d.update(kw)
        return ModelConfig(**d)
    return make


@pytest.fixture
def tiny_data(tmp_path):
    """Random-token dataset (3 train shards + val) in the TokenData layout."""
    rng = np.random.default_rng(0)

    def docs():
        for _ in range(300):
            yield rng.integers(0, VOCAB - 1, size=rng.integers(50, 400)).astype(np.uint16)
    d = tmp_path / "data"
    write_shards(docs(), str(d), shard_tokens=20_000, val_tokens=4_000)
    return str(d)


@pytest.fixture(autouse=True)
def _cpu_threads():
    torch.set_num_threads(2)
