#!/bin/bash
# Tokenize the downloaded FineWeb-Edu sample-10BT parquet files into GPT-2 uint16 shards (CPU only).
#   mkdir -p logs_prep && sbatch slurm/prepare_data.slurm
#SBATCH --job-name=hptp_prep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs_prep/%x_%j.out
#SBATCH --error=logs_prep/%x_%j.err

cd "${SLURM_SUBMIT_DIR}"
source slurm/della_env.sh
python scripts/prepare_data.py fineweb --src "${HPTP_RAW}/fineweb-edu/sample/10BT" --out "${HPTP_DATA}" \
    --val-tokens 20000000 --workers 32
