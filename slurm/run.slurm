#!/bin/bash
# Generic array runner: array task i runs line i of the JSONL config file given as $1.
# Submitted by slurm/submit_s3.sh, which adds the GPU type, time limit, array range and log paths.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
# --signal: Slurm sends SIGUSR1 to this script 5 min before the time limit. We then (1) create a stop file
# that the training loop checks every step and (2) forward the signal to Python as a backup. Python
# checkpoints at the next step and exits with code 99; we then requeue the array task, and the requeued
# task resumes from the checkpoint. (The stop file is the primary path: on 2026-11-28 the forwarded signal
# alone did not reach the training loop.)

CONFIG=$1
cd "${SLURM_SUBMIT_DIR}"
source slurm/della_env.sh
export HPTP_GIT_COMMIT=$(git rev-parse --short HEAD 2>/dev/null)
export HPTP_STOP_FILE="${TMPDIR}/stop_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
rm -f "${HPTP_STOP_FILE}"          # a requeued task starts fresh (the file is ours, inside hptp_primer/cache/tmp)

echo "host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} config=${CONFIG} commit=${HPTP_GIT_COMMIT}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python -m hptp.run_line "${CONFIG}" "${SLURM_ARRAY_TASK_ID}" &
PID=$!
trap 'echo "[run.slurm] got USR1: creating ${HPTP_STOP_FILE} and forwarding"; touch "${HPTP_STOP_FILE}"; kill -USR1 ${PID}' USR1
wait ${PID}; RC=$?
while kill -0 ${PID} 2>/dev/null; do wait ${PID}; RC=$?; done   # wait again if the trap interrupted wait
# If the trap interrupted `wait` (RC > 128) and Python exited before the loop above, bash still remembers the
# real exit status of the background job: fetch it (127 = unknown PID, i.e. nothing more to collect).
wait ${PID} 2>/dev/null; R2=$?
if [ "${R2}" -ne 127 ]; then RC=${R2}; fi

if [ "${RC}" -eq 99 ]; then
    echo "[run.slurm] checkpointed; requeueing ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exit 0
fi
exit ${RC}
