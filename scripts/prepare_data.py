"""Tokenize text into GPT-2 uint16 shards for hptp.data.TokenData.

FineWeb-Edu (Della; the parquet files must already be downloaded, compute nodes have no internet):
    python scripts/prepare_data.py fineweb --src $HPTP_RAW/fineweb-edu/sample/10BT \
        --out $HPTP_DATA --val-tokens 20000000 --workers 32

TinyStories (local smoke test; the text file is in data/, gitignored):
    python scripts/prepare_data.py tinystories --src data/TinyStoriesV2-GPT4-valid.txt \
        --out data/tinystories_gpt2 --val-tokens 300000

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["fineweb", "tinystories"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-tokens", type=int, default=20_000_000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.which == "fineweb":
        fineweb(a.src, a.out, a.val_tokens, a.workers)
    else:
        tinystories(a.src, a.out, a.val_tokens)


if __name__ == "__main__":
    main()
