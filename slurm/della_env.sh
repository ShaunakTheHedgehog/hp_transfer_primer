# Source this on Della (login node or inside a job), from the repo clone:   source slurm/della_env.sh
#
# Everything for this project lives in ONE new directory, HPTP_ROOT, so nothing else on Della is touched:
#   $HPTP_ROOT/repo      git clone of this repository (Slurm jobs are submitted from here; logs_<tag>/ land here)
#   $HPTP_ROOT/venv      Python virtual environment
#   $HPTP_ROOT/raw       downloaded FineWeb-Edu parquet files
#   $HPTP_ROOT/data      tokenized datasets (fineweb_edu_gpt2/, tinystories_gpt2/)
#   $HPTP_ROOT/runs      checkpoints, curves, coordinate logs, snapshots
#   $HPTP_ROOT/results   one parquet row per finished run
#   $HPTP_ROOT/smoke     smoke-test configs, runs and results
#   $HPTP_ROOT/cache     every cache a tool would otherwise write under $HOME
# The lab's group scratch is /scratch/gpfs/JWPILLOW; our member folder there is shaunak/ (not the NetID).
export HPTP_ROOT=${HPTP_ROOT:-/scratch/gpfs/JWPILLOW/shaunak/hptp_primer}
export HPTP_PY_MODULE=${HPTP_PY_MODULE:-anaconda3/2026.7}   # only provides the python3 the venv was built from

module purge
module load "${HPTP_PY_MODULE}"
source "${HPTP_ROOT}/venv/bin/activate"

export HPTP_RAW=${HPTP_ROOT}/raw
export HPTP_DATA=${HPTP_ROOT}/data/fineweb_edu_gpt2       # tokenized uint16 shards + val.bin + meta.json
export HPTP_RUNS=${HPTP_ROOT}/runs
export HPTP_RESULTS=${HPTP_ROOT}/results

# caches: keep all of them inside HPTP_ROOT
export XDG_CACHE_HOME=${HPTP_ROOT}/cache/xdg
export PIP_CACHE_DIR=${HPTP_ROOT}/cache/pip
export TIKTOKEN_CACHE_DIR=${HPTP_ROOT}/cache/tiktoken     # GPT-2 BPE files (fetched once on the login node)
export HF_HOME=${HPTP_ROOT}/cache/hf
export TORCHINDUCTOR_CACHE_DIR=${HPTP_ROOT}/cache/inductor
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True    # less GPU memory fragmentation (no effect on numerics)
export TRITON_DEFAULT_FP_FUSION=1                        # pin Triton's FP-fusion default (changes in Triton 3.10)
export TRITON_CACHE_DIR=${HPTP_ROOT}/cache/triton
export CUDA_CACHE_PATH=${HPTP_ROOT}/cache/nv
export MPLCONFIGDIR=${HPTP_ROOT}/cache/matplotlib
export WANDB_MODE=offline
export WANDB_DIR=${HPTP_RUNS}
export WANDB_CONFIG_DIR=${HPTP_ROOT}/cache/wandb
export WANDB_CACHE_DIR=${HPTP_ROOT}/cache/wandb
export TMPDIR=${HPTP_ROOT}/cache/tmp                     # temporary files (tests, compiler) stay here too
mkdir -p "${TMPDIR}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
