"""Merge per-run result rows into one parquet per phase.

    python scripts/collect_results.py --raw results/raw --out results/s3 A1 A2 A3
    python scripts/collect_results.py --raw results/raw --out results/s3 --all

Each run writes <raw>/<phase>/<run_id>.parquet (train: 1 row; coord check: steps+1 rows). Re-running is safe.
"""
import argparse
import glob
import os

import pandas as pd


def collect(raw, phase):
    files = sorted(glob.glob(os.path.join(raw, phase, "*.parquet")))
    if not files:
        return None
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phases", nargs="*")
    ap.add_argument("--raw", default=os.environ.get("HPTP_RESULTS", "results/raw"))
    ap.add_argument("--out", default="results/s3")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    phases = a.phases
    if a.all:
        phases = sorted(d for d in os.listdir(a.raw) if os.path.isdir(os.path.join(a.raw, d)))
    os.makedirs(a.out, exist_ok=True)
    for ph in phases:
        df = collect(a.raw, ph)
        if df is None:
            print(f"{ph}: no results")
            continue
        p = os.path.join(a.out, f"{ph}.parquet")
        df.to_parquet(p)
        extra = ""
        if "diverged" in df:
            extra = f", {int(df.diverged.sum())} diverged"
        print(f"{ph}: {df.run_id.nunique()} runs ({len(df)} rows{extra}) -> {p}")
        blocks = collect(os.path.join(a.raw, ph), "blocks")      # coordinate gates: per-block rows
        if blocks is not None:
            pb = os.path.join(a.out, f"{ph}_blocks.parquet")
            blocks.to_parquet(pb)
            print(f"{ph}: per-block rows -> {pb}")


if __name__ == "__main__":
    main()
