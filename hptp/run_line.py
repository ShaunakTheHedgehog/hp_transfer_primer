"""Run line `index` of a JSONL config file, dispatching on its "kind" (train | coord).

Used by slurm/run.slurm (index = SLURM_ARRAY_TASK_ID) and by hptp.local_runner.
"""
from __future__ import annotations

import argparse
import json
import sys


def run(d: dict, force: bool = False):
    if d.get("kind", "train") == "coord":
        from hptp import coordcheck
        coordcheck.main(["--json", json.dumps(d)] + (["--force"] if force else []))
    else:
        from hptp import train
        train.train(train.RunConfig.from_dict(d), force=force)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("index", type=int)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.config) as f:
        lines = [l for l in f if l.strip()]
    if a.index >= len(lines):
        print(f"index {a.index} out of range ({len(lines)} lines)", file=sys.stderr)
        sys.exit(2)
    run(json.loads(lines[a.index]), force=a.force)


if __name__ == "__main__":
    main()
