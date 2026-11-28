"""llm.c pre-tokenized FineWeb-Edu shards: header handling, checks, meta.json, and that TokenData reads the tokens
after the 1024-byte header exactly (and never the header itself)."""
import json
import os

import numpy as np
import pytest

from hptp.data import EOT, TokenData
from scripts import prepare_data as pdp


def _write_llmc(path, toks, magic=pdp.LLMC_MAGIC, version=pdp.LLMC_VERSION, n=None):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = magic, version, len(toks) if n is None else n
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(toks, dtype=np.uint16).tobytes())


def _stream(rng, n_tokens, vocab=50000):
    out = []
    while len(out) < n_tokens:                       # llm.c layout: EOT, document, EOT, document, ...
        out.append(EOT)
        out.extend(rng.integers(0, vocab, size=int(rng.integers(20, 200))).tolist())
    return np.array(out[:n_tokens], dtype=np.uint16)


@pytest.fixture
def llmc_dir(tmp_path):
    rng = np.random.default_rng(0)
    files = pdp.llmc_files(2)
    streams = {f: _stream(rng, 5000 + 700 * i) for i, f in enumerate(files)}
    for f, t in streams.items():
        _write_llmc(tmp_path / f, t)
    return tmp_path, files, streams


def test_file_list():
    f = pdp.llmc_files(28)
    assert f[0] == "edu_fineweb_val_000000.bin" and len(f) == 29 and len(set(f)) == 29
    assert f[1] == "edu_fineweb_train_000001.bin" and f[-1] == "edu_fineweb_train_000998.bin"


def test_meta_and_loader_skip_header(llmc_dir):
    d, files, streams = llmc_dir
    meta = pdp.llmc(str(d), 2, roundtrip=False)
    assert meta["header_bytes"] == 1024 and meta["val"] == files[0] and meta["train_shards"] == files[1:]
    assert meta["n_train_tokens"] == sum(len(streams[f]) for f in files[1:])
    assert json.load(open(d / "meta.json")) == meta
    T = 16
    data = TokenData(str(d), T)
    assert data.n_seq == sum((len(streams[f]) - 1) // T for f in files[1:])
    first = data.get_seqs(np.array([0]))[0]
    assert np.array_equal(first, streams[files[1]][:T + 1].astype(np.int64))       # starts after the header
    second_shard = data.get_seqs(np.array([int(data.cum[1])]))[0]
    assert np.array_equal(second_shard, streams[files[2]][:T + 1].astype(np.int64))
    v = next(data.val_batches(4 * T, 4))
    assert np.array_equal(v[0], streams[files[0]][:T + 1].astype(np.int64))
    # a loader that ignored the header would read 512 junk tokens first: make sure that is detectable
    raw = np.fromfile(d / files[1], dtype=np.uint16)
    assert not np.array_equal(raw[:T + 1].astype(np.int64), first)


def test_checks_reject_bad_files(tmp_path):
    t = _stream(np.random.default_rng(1), 1000)
    _write_llmc(tmp_path / "bad_magic.bin", t, magic=123)
    _write_llmc(tmp_path / "bad_count.bin", t, n=999)
    t2 = t.copy()
    t2[5] = 50300                                   # outside the GPT-2 vocabulary
    _write_llmc(tmp_path / "bad_token.bin", t2)
    for name in ("bad_magic.bin", "bad_count.bin", "bad_token.bin"):
        with pytest.raises(SystemExit):
            pdp.llmc_check_file(str(tmp_path / name))


def test_roundtrip_with_real_gpt2(tmp_path):
    """Documents encoded with our GPT-2 tokenizer, in llm.c layout, pass the decode/re-encode check."""
    try:
        enc = pdp.gpt2_encoder()
    except Exception as e:                          # tokenizer files not cached and no network
        pytest.skip(f"GPT-2 tokenizer unavailable: {e}")
    docs = ["The mitochondria is the powerhouse of the cell.", "Photosynthesis converts light into chemical energy.",
            "A prime number has exactly two divisors.", "Water boils at 100 degrees Celsius at sea level.",
            "Neurons communicate through synapses."]
    toks = []
    for d in docs:
        toks += [EOT] + enc.encode_ordinary(d)
    toks += [EOT]
    _write_llmc(tmp_path / "ok.bin", toks)
    r = pdp.llmc_check_file(str(tmp_path / "ok.bin"), enc)
    assert r["roundtrip_docs_ok"] == 3 and r["n_eot"] == len(docs) + 1
