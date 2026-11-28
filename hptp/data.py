"""Token data: uint16 shards of GPT-2 tokens, seeded non-repeating sequence order, fixed validation set.

Layout of a prepared dataset directory:
    meta.json               {"tokenizer": "gpt2", "eot": 50256, "train_shards": [...], "val": "val.bin",
                             "header_bytes": 0, ...}
    train_000.bin ...       uint16 token streams (documents separated by the EOT token)
    val.bin                 held-out uint16 stream
`header_bytes` (default 0) is skipped at the start of every file: llm.c's token shards begin with a 1024-byte
header (256 int32: magic 20240520, version 1, token count, zeros) before the uint16 tokens.

Training sequences are non-overlapping windows of T+1 tokens (stride T) that never cross a shard boundary.
The visiting order is a permutation drawn from numpy's PCG64 with the run's data seed, so every run with
the same seed sees the same sequences in the same order (common random numbers across eta and depth),
and step t of a run always reads the same batch, which makes resuming exact.
"""
from __future__ import annotations

import json
import os
import threading
import queue

import numpy as np
import torch

EOT = 50256


class TokenData:
    def __init__(self, data_dir: str, seq_len: int):
        self.dir = data_dir
        self.T = seq_len
        with open(os.path.join(data_dir, "meta.json")) as f:
            self.meta = json.load(f)
        off = int(self.meta.get("header_bytes", 0))
        self.shards = [np.memmap(os.path.join(data_dir, s), dtype=np.uint16, mode="r", offset=off)
                       for s in self.meta["train_shards"]]
        self.n_seq_per_shard = np.array([(len(s) - 1) // seq_len for s in self.shards], dtype=np.int64)
        self.cum = np.concatenate([[0], np.cumsum(self.n_seq_per_shard)])
        self.n_seq = int(self.cum[-1])
        self.val = np.memmap(os.path.join(data_dir, self.meta["val"]), dtype=np.uint16, mode="r", offset=off)
        self._perm_cache = {}

    @property
    def n_train_tokens(self) -> int:
        return self.n_seq * self.T

    def order(self, seed: int, n_needed: int) -> np.ndarray:
        if n_needed > self.n_seq:
            raise ValueError(f"run needs {n_needed} sequences but the data has only {self.n_seq} "
                             f"(= {self.n_train_tokens / 1e9:.2f}B tokens at T={self.T})")
        if seed not in self._perm_cache:
            self._perm_cache[seed] = np.random.Generator(np.random.PCG64(seed)).permutation(self.n_seq)
        return self._perm_cache[seed][:n_needed]

    def get_seqs(self, idx: np.ndarray) -> np.ndarray:
        """(len(idx), T+1) int64 array of training windows."""
        out = np.empty((len(idx), self.T + 1), dtype=np.int64)
        shard = np.searchsorted(self.cum, idx, side="right") - 1
        for r, (i, s) in enumerate(zip(idx, shard)):
            off = (int(i) - int(self.cum[s])) * self.T
            out[r] = self.shards[s][off: off + self.T + 1]
        return out

    def val_batches(self, n_tokens: int, batch_seqs: int):
        """Fixed validation windows from the start of val.bin, yielded as (B, T+1) int64 arrays."""
        n_seq = min(n_tokens // self.T, (len(self.val) - 1) // self.T)
        for i in range(0, n_seq, batch_seqs):
            j = min(n_seq, i + batch_seqs)
            out = np.stack([self.val[k * self.T: k * self.T + self.T + 1] for k in range(i, j)]).astype(np.int64)
            yield out


class BatchStream:
    """Yields (step, micro_idx, x, y) tensors on `device` for a run, starting at `start_step`.

    Batch of step t = sequences order[t*B:(t+1)*B], split into micro-batches of size `micro`.
    A background thread prefetches host batches.
    """
    def __init__(self, data: TokenData, order: np.ndarray, batch_size: int, micro: int, start_step: int,
                 steps: int, device, prefetch: int = 4):
        assert batch_size % micro == 0, "micro-batch must divide the batch size"
        self.data, self.order, self.B, self.micro = data, order, batch_size, micro
        self.start, self.steps, self.device = start_step, steps, torch.device(device)
        self.q: queue.Queue = queue.Queue(maxsize=prefetch)
        self.th = threading.Thread(target=self._fill, daemon=True)
        self.th.start()

    def _fill(self):
        pin = self.device.type == "cuda"
        for t in range(self.start, self.steps):
            seqs = torch.from_numpy(self.data.get_seqs(self.order[t * self.B:(t + 1) * self.B]))
            if pin:
                seqs = seqs.pin_memory()
            self.q.put((t, seqs))
        self.q.put(None)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            t, seqs = item
            seqs = seqs.to(self.device, non_blocking=True)
            yield t, [(seqs[i:i + self.micro, :-1], seqs[i:i + self.micro, 1:])
                      for i in range(0, self.B, self.micro)]


# ---------------------------------------------------------------- preparation helpers
def write_shards(token_iter, out_dir: str, shard_tokens: int = 200_000_000, val_tokens: int = 0,
                 prefix: str = "train") -> dict:
    """Write an iterator of 1-D uint16 token arrays into val.bin (first `val_tokens`) and train shards."""
    os.makedirs(out_dir, exist_ok=True)
    shards, buf, n_buf, k = [], [], 0, 0
    val_buf, n_val = [], 0

    def flush(final=False):
        nonlocal buf, n_buf, k
        if not buf:
            return
        arr = np.concatenate(buf)
        name = f"{prefix}_{k:03d}.bin"
        arr.astype(np.uint16).tofile(os.path.join(out_dir, name))
        shards.append(name)
        k += 1
        buf, n_buf = [], 0

    for toks in token_iter:
        toks = np.asarray(toks, dtype=np.uint16)
        if n_val < val_tokens:
            val_buf.append(toks)
            n_val += len(toks)
            continue
        buf.append(toks)
        n_buf += len(toks)
        if n_buf >= shard_tokens:
            flush()
    flush(final=True)
    if val_buf:
        np.concatenate(val_buf).astype(np.uint16).tofile(os.path.join(out_dir, "val.bin"))
    meta = dict(tokenizer="gpt2", eot=EOT, train_shards=shards, val="val.bin",
                n_train_tokens=int(sum(os.path.getsize(os.path.join(out_dir, s)) // 2 for s in shards)),
                n_val_tokens=int(n_val))
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def gpt2_encoder():
    import tiktoken
    return tiktoken.get_encoding("gpt2")


def encode_docs(enc, docs):
    """GPT-2 BPE per document with an EOT token appended (no special tokens inside documents)."""
    out = []
    for ids in enc.encode_ordinary_batch(list(docs)):
        ids.append(EOT)
        out.append(np.asarray(ids, dtype=np.uint16))
    return out
