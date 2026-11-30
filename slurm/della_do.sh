#!/bin/bash
# The ONLY entry point for commands sent to Della from the Mac (see notes/suite03_recipe.md §9).
#
#   ssh della-gpu bash /scratch/gpfs/JWPILLOW/shaunak/hptp_primer/repo/slurm/della_do.sh ACTION [ARGS]
#
# Every action starts inside hptp_primer/repo with slurm/della_env.sh loaded, and reads or writes only inside
# hptp_primer (plus Slurm's own job records). There is deliberately no action that deletes files or cancels jobs.
#
# Actions
#   status                  your Slurm jobs (squeue --me) and the size of hptp_primer          [read-only]
#   jobs  JOBID             accounting for one job: state, elapsed time, exit code             [read-only]
#   tail  LOGDIR [N] [PAT]  last N (default 30) lines of the newest log in repo/LOGDIR whose name contains PAT
#                           (e.g. 18514191_0.err)                                               [read-only]
#   space                   size of each hptp_primer subfolder, phases in runs/ and results/, checkquota [read-only]
#   pull                    git pull --ff-only of the repo clone                               [writes repo/]
#   configs PHASE [FROM]    write the run configs of PHASE (FROM: collected parquet for follow-up phases)
#   submit  PHASE TAG       submit PHASE's configs as Slurm array jobs, logs in repo/logs_TAG/ [submits jobs]
#   collect PHASE...        merge per-run results into $HPTP_ROOT/collected/PHASE.parquet
ROOT=/scratch/gpfs/JWPILLOW/shaunak/hptp_primer
cd "${ROOT}/repo" || exit 1
source slurm/della_env.sh >/dev/null
set -euo pipefail          # strict mode only after sourcing (the module system is not written for it)

ok_phase() { [[ "$1" =~ ^(pilot|mbprobe|mbprobe2|requeue|requeue2|clip|F2A0|F2eta|F2sigma|F2seeds|F2x|A0|AT0|AT0x|A1|AT1|A2|A3|A1x|A3x|B0|B1|B2|B3|B1x)$ ]] \
             || { echo "refused: unknown phase '$1'"; exit 2; }; }
ok_name()  { [[ "$1" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "refused: bad name '$1'"; exit 2; }; }

ACTION=${1:-}
shift || true
case "${ACTION}" in
  status)
    squeue --me
    du -sh "${ROOT}" ;;
  jobs)
    [[ "${1:-}" =~ ^[0-9]+$ ]] || { echo "usage: jobs JOBID"; exit 2; }
    sacct -j "$1" --format=JobID%22,JobName%18,State,Elapsed,ExitCode -X ;;
  tail)
    ok_name "${1:-}"
    n=${2:-30}; [[ "$n" =~ ^[0-9]+$ ]] || { echo "refused: N must be a number"; exit 2; }
    pat=${3:-}
    [[ -z "$pat" || "$pat" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "refused: bad pattern '$pat'"; exit 2; }
    f=$(ls -t "$1"/*"${pat}"* 2>/dev/null | grep -E '\.(out|err)$' | head -n 1 || true)
    [ -n "$f" ] || { echo "no logs in repo/$1"; exit 1; }
    echo "== $f"; tail -n "$n" "$f" ;;
  space)
    du -sh "${ROOT}"/*/         # subfolders first: du counts each directory once, so the total must come last
    du -sh "${ROOT}"
    for d in runs results; do echo "== ${d}/ phases:"; ls "${ROOT}/${d}" 2>/dev/null || echo "(none)"; done
    checkquota ;;
  pull)
    git pull --ff-only
    git log --oneline -1 ;;
  configs)
    ok_phase "${1:-}"
    if [ -n "${2:-}" ]; then
      ok_name "$(basename "$2" .parquet)"
      python suites/s3_completep/make_configs.py "$1" --from "${ROOT}/collected/$(basename "$2")"
    else
      python suites/s3_completep/make_configs.py "$1"
    fi ;;
  submit)
    ok_phase "${1:-}"; ok_name "${2:-}"
    bash slurm/submit_s3.sh "$1" "$2" ;;
  collect)
    [ $# -ge 1 ] || { echo "usage: collect PHASE..."; exit 2; }
    for p in "$@"; do ok_phase "$p"; done
    python scripts/collect_results.py --raw "${HPTP_RESULTS}" --out "${ROOT}/collected" "$@" ;;
  *)
    echo "usage: della_do.sh {status|jobs|tail|space|pull|configs|submit|collect} ..."; exit 2 ;;
esac
