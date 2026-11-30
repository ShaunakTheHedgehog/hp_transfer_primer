#!/bin/bash
# Submit one Suite 3 phase as Slurm job arrays, one array per GPU class.
#
#   bash slurm/submit_s3.sh PHASE RUN_TAG [--dry-run]
#   e.g. bash slurm/submit_s3.sh A1 s3A1_v1
#
# Reads slurm/configs/s3/${PHASE}_<class>.jsonl (written by suites/s3_completep/make_configs.py).
# Logs go to logs_${RUN_TAG}/<jobname>_<jobid>_<task>.{out,err}.
# Throttles (max array tasks running at once) keep us a good citizen: MIG 14 (1/7 GPU each), gpu40 12, whole A100 12
# (Ladder A plan, notes/suite03_recipe.md Sec. 7a; override with THR_MIG / THR_GPU40 / THR_FULL).
set -euo pipefail
PHASE=$1
TAG=$2
DRY=${3:-}
CFG_DIR=${CFG_DIR:-slurm/configs/s3}
FULL_CONSTRAINT=${FULL_CONSTRAINT:-"nomig&gpu40"}     # set to gpu80 if the full-A100-40GB queue is long

mkdir -p "logs_${TAG}"
files=()
for c in mig gpu40 full full_short; do                 # exact names, so phase "smoke" never matches "smoke_f2"
    [ -f "${CFG_DIR}/${PHASE}_${c}.jsonl" ] && files+=("${CFG_DIR}/${PHASE}_${c}.jsonl")
done
[ ${#files[@]} -eq 0 ] && { echo "no config files ${CFG_DIR}/${PHASE}_{mig,gpu40,full,full_short}.jsonl"; exit 1; }

for f in "${files[@]}"; do
    cls=$(basename "$f" .jsonl); cls=${cls#${PHASE}_}
    n=$(grep -c . "$f")
    # time limit from the largest estimated A100-hours in the file (notes field "est_a100_h=..");
    # an explicit "tlim_h=.." (measured speeds, e.g. the Fig. 2 ladder) overrides the estimate
    read -r est tl <<< "$(python3 -c "
import json,sys
m=0.0; t=0.0
for l in open('$f'):
    d=json.loads(l); n=d.get('notes','')
    e=float(n.split('est_a100_h=')[1].split(';')[0]) if 'est_a100_h=' in n else 0.25   # coord checks: short
    if d.get('max_steps'): e=min(e,0.25)
    e*=d.get('stop_after_frac',1.0)
    m=max(m,e)
    if 'tlim_h=' in n: t=max(t, float(n.split('tlim_h=')[1].split(';')[0])*d.get('stop_after_frac',1.0))
print(m, t)")"
    case "$cls" in
        mig)   opts=(--partition=mig --gres=gpu:1 --cpus-per-task=1); factor=10.5; thr=${THR_MIG:-14} ;;
        gpu40) opts=(--gres=gpu:1 --constraint=gpu40 --cpus-per-task=4 --mem=48G); factor=3.0; thr=${THR_GPU40:-12} ;;
        full)  opts=(--gres=gpu:1 --constraint="${FULL_CONSTRAINT}" --cpus-per-task=4 --mem=64G); factor=1.5; thr=${THR_FULL:-12} ;;
        full_short) opts=(--gres=gpu:1 --constraint="${FULL_CONSTRAINT}" --cpus-per-task=4 --mem=64G --signal=B:USR1@360); factor=0; thr=1 ;;
        local) echo "skip $f (local only)"; continue ;;
        *) echo "unknown class $cls"; exit 1 ;;
    esac
    if [ "$cls" = "full_short" ]; then
        tlim="00:12:00"                     # requeue test: hit the limit on purpose
    else
        tlim=$(python3 -c "import math; t=$tl; h=min(24.0, max(1.0, t if t > 0 else $est*$factor + 0.75)); print(f'{int(h):02d}:{int((h%1)*60):02d}:00')")
    fi
    cmd=(sbatch --job-name="${TAG}_${cls}" --array="0-$((n-1))%${thr}" --time="${tlim}" "${opts[@]}"
         --output="logs_${TAG}/%x_%A_%a.out" --error="logs_${TAG}/%x_%A_%a.err" --open-mode=append
         slurm/run.slurm "$f")
    echo "${cmd[*]}"
    if [ "$DRY" != "--dry-run" ]; then "${cmd[@]}"; fi
done
