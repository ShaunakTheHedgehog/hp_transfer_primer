#!/bin/bash
# Smoke test on one Della GPU: every smoke phase (toy size, TinyStories tokens), run by the same local runner
# and run_line entry point the Mac used, then collected. Submit from the repo clone:
#   mkdir -p logs_smoke && sbatch slurm/smoke.slurm
# Needs $HPTP_ROOT/data/tinystories_gpt2 (copied from the Mac). Outputs go to $HPTP_ROOT/smoke/.
#SBATCH --job-name=hptp_smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu40
#SBATCH --time=02:00:00
#SBATCH --output=logs_smoke/%x_%j.out
#SBATCH --error=logs_smoke/%x_%j.err
cd "${SLURM_SUBMIT_DIR}"
source slurm/della_env.sh
set -eo pipefail          # after sourcing: the module system is not written for strict mode
export HPTP_DATA=${HPTP_ROOT}/data/tinystories_gpt2
export HPTP_RUNS=${HPTP_ROOT}/smoke/runs
export HPTP_RESULTS=${HPTP_ROOT}/smoke/results
PHASES=${SMOKE_PHASES:-"smoke smoke_f2 smoke_cdepth smoke_cwidth"}
CFG=${HPTP_ROOT}/smoke/configs
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python suites/s3_completep/make_configs.py ${PHASES} --out "${CFG}"
files=()
for ph in ${PHASES}; do files+=("${CFG}/${ph}_local.jsonl"); done
python -m hptp.local_runner "${files[@]}" --workers "${SMOKE_WORKERS:-4}" --log-dir "logs_smoke/runs_${SLURM_JOB_ID}"
python scripts/collect_results.py --raw "${HPTP_RESULTS}" --out "${HPTP_ROOT}/smoke/collected" ${PHASES}
