"""Tokenize text into GPT-2 uint16 shards for hptp.data.TokenData.

FineWeb-Edu (Della; the parquet files must already be downloaded, compute nodes have no internet):
    python scripts/prepare_data.py fineweb --src $HPTP_RAW/fineweb-edu/sample/10BT \
        --out $HPTP_DATA --val-tokens 20000000 --workers 32

TinyStories (local smoke test; the text file is in data/, gitignored):
    python scripts/prepare_data.py tinystories --src data/TinyStoriesV2-GPT4-valid.txt \
        --out data/tinystories_gpt2 --val-tokens 300000

Main runs instead use llm.c's pre-tokenized FineWeb-Edu shards (GPT-2 tokens, 1024-byte header per file):
    hf download karpathy/fineweb-edu-100B-gpt2-token-shards --repo-type dataset --local-dir $HPTP_DATA \
        $(for f in $(python scripts/prepare_data.py llmc-files --n-train 28); do echo --include $f; done)
    python scripts/prepare_data.py llmc --out $HPTP_DATA --n-train 28      # checks every file, writes meta.json

Output: train_XXX.bin shards (one per parquet file for FineWeb), val.bin, meta.json. The validation set is the
first `val-tokens` tokens (whole documents) of the LAST parquet file, removed from its training shard.
tiktoken needs its GPT-2 BPE files; on Della fetch them once on the login node with TIKTOKEN_CACHE_DIR set
(see slurm/della_env.sh), so the compute job finds them in the cache.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from hptp.data import EOT, encode_docs, gpt2_encoder, write_shards  # noqa: E402


def _tok_parquet(args):
    path, out_path = args
    import pyarrow.parquet as pq
    enc = gpt2_encoder()
    pf = pq.ParquetFile(path)
    n = 0
    with open(out_path, "wb") as f:
        for rb in pf.iter_batches(batch_size=4096, columns=["text"]):
            for arr in encode_docs(enc, rb.column(0).to_pylist()):
                arr.tofile(f)
                n += len(arr)
    return out_path, n


def fineweb(src, out, val_tokens, workers):
    files = sorted(glob.glob(os.path.join(src, "*.parquet")))
    if not files:
        raise SystemExit(f"no parquet files under {src}")
    os.makedirs(out, exist_ok=True)
    jobs = [(p, os.path.join(out, f"train_{i:03d}.bin")) for i, p in enumerate(files)]
    t0 = time.time()
    with Pool(workers) as pool:
        done = []
        for path, n in pool.imap_unordered(_tok_parquet, jobs):
            done.append((path, n))
            print(f"[{time.time() - t0:6.0f}s] {os.path.basename(path)}: {n/1e6:.1f}M tokens", flush=True)
    shards = [os.path.basename(o) for _, o in jobs]
    # carve the validation set (whole documents) from the start of the last shard
    last = os.path.join(out, shards[-1])
    toks = np.fromfile(last, dtype=np.uint16)
    eots = np.flatnonzero(toks == EOT)
    if val_tokens > 0 and (len(eots) == 0 or eots[-1] < val_tokens):
        raise SystemExit(f"--val-tokens {val_tokens} exceeds the last file ({len(toks)} tokens, "
                         f"last document ends at {int(eots[-1]) + 1 if len(eots) else 0}); use a smaller value")
    cut = int(eots[np.searchsorted(eots, val_tokens)]) + 1 if val_tokens > 0 else 0
    toks[:cut].tofile(os.path.join(out, "val.bin"))
    toks[cut:].tofile(last)
    n_train = sum(os.path.getsize(os.path.join(out, s)) // 2 for s in shards)
    meta = dict(tokenizer="gpt2", eot=EOT, train_shards=shards, val="val.bin", n_train_tokens=int(n_train),
                n_val_tokens=int(cut), source=os.path.abspath(src), n_files=len(files))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))


def tinystories(src, out, val_tokens):
    enc = gpt2_encoder()
    text = open(src, encoding="utf-8").read()
    docs = [d.strip() for d in text.split("<|endoftext|>") if d.strip()]

    def it():
        for i in range(0, len(docs), 2048):
            yield from encode_docs(enc, docs[i:i + 2048])
    meta = write_shards(it(), out, shard_tokens=2_000_000, val_tokens=val_tokens)
    print(json.dumps(meta, indent=1))


# ---------------------------------------------------------------- llm.c pre-tokenized FineWeb-Edu (main runs)
LLMC_REPO = "karpathy/fineweb-edu-100B-gpt2-token-shards"   # GPT-2 tokens made by llm.c's dev/data/fineweb.py
LLMC_MAGIC, LLMC_VERSION, LLMC_HEADER = 20240520, 1, 1024
LLMC_LAST_TRAIN = 998                                          # train shards 000001 .. 000998 (100M tokens each)


def llmc_files(n_train: int) -> list[str]:
    """The validation shard plus n_train training shards spread evenly over the whole set (the shards follow the
    dataset's internal order, so an even spread mixes crawl dumps)."""
    idx = sorted({int(round(x)) for x in np.linspace(1, LLMC_LAST_TRAIN, n_train)})
    assert len(idx) == n_train
    return ["edu_fineweb_val_000000.bin"] + [f"edu_fineweb_train_{i:06d}.bin" for i in idx]


def llmc_check_file(path: str, enc=None, n_docs: int = 3, vocab: int = 50257) -> dict:
    """Header (magic, version, token count = file size), token range, EOT rate, and (if `enc` is given) that a few
    whole documents decode to text and re-encode to exactly the same tokens with our GPT-2 tokenizer."""
    header = np.fromfile(path, dtype=np.int32, count=256)
    if header[0] != LLMC_MAGIC or header[1] != LLMC_VERSION:
        raise SystemExit(f"{path}: not an llm.c GPT-2 token file (magic {header[0]}, version {header[1]})")
    n = int(header[2])
    size = os.path.getsize(path)
    if size != LLMC_HEADER + 2 * n:
        raise SystemExit(f"{path}: header says {n} tokens but the file has {(size - LLMC_HEADER) / 2} tokens")
    toks = np.memmap(path, dtype=np.uint16, mode="r", offset=LLMC_HEADER)
    if int(toks.max()) >= vocab:
        raise SystemExit(f"{path}: token id {int(toks.max())} outside the GPT-2 vocabulary")
    eots = np.flatnonzero(toks == EOT)
    out = dict(file=os.path.basename(path), tokens=n, n_eot=int(len(eots)), mean_doc_len=n / max(len(eots), 1))
    if enc is not None and len(eots) > n_docs + 1:
        picks = np.linspace(0, len(eots) - 2, n_docs).astype(int)
        for j in picks:                                        # llm.c puts EOT *before* each document
            doc = toks[eots[j] + 1: eots[j + 1]].astype(np.int64).tolist()
            text = enc.decode(doc)
            if enc.encode_ordinary(text) != doc:
                raise SystemExit(f"{path}: document at token {eots[j]} does not round-trip through GPT-2 BPE")
        out["roundtrip_docs_ok"] = len(picks)
        out["sample_text"] = enc.decode(toks[eots[picks[0]] + 1: eots[picks[0]] + 120].astype(np.int64).tolist())
    return out


def llmc(data_dir: str, n_train: int, roundtrip: bool = True):
    """Check downloaded llm.c shards in data_dir and write meta.json for hptp.data.TokenData."""
    files = llmc_files(n_train)
    missing = [f for f in files if not os.path.exists(os.path.join(data_dir, f))]
    if missing:
        raise SystemExit(f"missing {len(missing)} files, e.g. {missing[:3]}")
    enc = gpt2_encoder() if roundtrip else None
    reports = [llmc_check_file(os.path.join(data_dir, f), enc) for f in files]
    for r in reports:
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items() if k != "sample_text"})
    if roundtrip:
        print("sample text from the validation shard:", repr(reports[0]["sample_text"]))
    meta = dict(tokenizer="gpt2", eot=EOT, eot_position="before_each_document", header_bytes=LLMC_HEADER,
                train_shards=files[1:], val=files[0], n_train_tokens=int(sum(r["tokens"] for r in reports[1:])),
                n_val_tokens=int(reports[0]["tokens"]), source=f"hf://datasets/{LLMC_REPO}",
                n_files=len(files))
    with open(os.path.join(data_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["fineweb", "tinystories", "llmc", "llmc-files"])
    ap.add_argument("--src")
    ap.add_argument("--out")
    ap.add_argument("--n-train", type=int, default=28)
    ap.add_argument("--no-roundtrip", action="store_true")
    ap.add_argument("--val-tokens", type=int, default=20_000_000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.which == "llmc-files":            # file names for `hf download ... --include`
        print(" ".join(llmc_files(a.n_train)))
    elif a.which == "llmc":
        llmc(a.out, a.n_train, roundtrip=not a.no_roundtrip)
    elif a.which == "fineweb":
        fineweb(a.src, a.out, a.val_tokens, a.workers)
    else:
        tinystories(a.src, a.out, a.val_tokens)


if __name__ == "__main__":
    main()
