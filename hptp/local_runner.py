"""Run every line of one or more JSONL config files locally with a few worker processes (Mac smoke tests).

    python -m hptp.local_runner slurm/configs/s3/smoke_*.jsonl --workers 3

Each worker is a separate `python -m hptp.run_line FILE i` process, exactly what slurm/run.slurm runs per
array task, so the local smoke test exercises the same entry point as Della. Biggest runs go first.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--log-dir", default=None)
    a = ap.parse_args(argv)
    tasks = []
    for path in a.configs:
        with open(path) as f:
            lines = [l for l in f if l.strip()]
        for i, l in enumerate(lines):
            d = json.loads(l)
            tasks.append((d.get("N", 0) ** 2 * d.get("L", 0), path, i, d["run_id"]))
    tasks.sort(key=lambda x: -x[0])
    log_dir = a.log_dir or "logs_local"
    os.makedirs(log_dir, exist_ok=True)
    running, failed, t0 = [], [], time.time()
    while tasks or running:
        while tasks and len(running) < a.workers:
            _, path, i, rid = tasks.pop(0)
            out = open(os.path.join(log_dir, f"{rid}.out"), "w")
            p = subprocess.Popen([sys.executable, "-m", "hptp.run_line", path, str(i)], stdout=out,
                                 stderr=subprocess.STDOUT)
            running.append((p, rid, out))
        time.sleep(0.5)
        for item in list(running):
            p, rid, out = item
            if p.poll() is not None:
                out.close()
                running.remove(item)
                status = "ok" if p.returncode == 0 else f"FAILED ({p.returncode})"
                if p.returncode != 0:
                    failed.append(rid)
                print(f"[{time.time() - t0:7.0f}s] {rid}: {status}", flush=True)
    print(f"done; {len(failed)} failed: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
