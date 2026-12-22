#!/bin/bash
#SBATCH --job-name=super-checkpoint-eval
#SBATCH --account=project_465002751
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem=0
#SBATCH --time=08:00:00
set -euo pipefail
ROOT=/scratch/project_465002751/rasmus
source "$ROOT/artifacts/training/nemotron-super-r5-launch-20260914/optimized-eval/environment.sh"
# Use the validated four-token MTP variant for the 64K checkpoint suites.
# Preserve the larger KV budget for 128K RULER/agent suites. Explicit 0 is rollback.
case "${NEMOTRON_EVAL_MTP:-1}" in
  0|1) ;;
  *) echo "NEMOTRON_EVAL_MTP must be 0 or 1" >&2; exit 1 ;;
esac
export NEMOTRON_MTP_TOKENS=0
if [[ "${CTX:-131072}" == "65536" && "${NEMOTRON_EVAL_MTP:-1}" == "1" ]]; then
  [[ -f "$ROOT/artifacts/training/nemotron-super-r5-launch-20260914/optimized-eval-mtp4/APPROVED.json" ]]
  source "$ROOT/artifacts/training/nemotron-super-r5-launch-20260914/optimized-eval-mtp4/environment.sh"
fi
# Short evaluation batches: same MTP kernels, larger scheduler capacity.
# User requested direct activation without a benchmark (2026-09-15).
# Explicit 8 keeps the original profile and client concurrency.
case "${NEMOTRON_EVAL_SHORT_CONCURRENCY:-32}" in
  8|32) ;;
  *) echo "NEMOTRON_EVAL_SHORT_CONCURRENCY must be 8 or 32" >&2; exit 1 ;;
esac
export DFM_EVALS_SHORT_TASK_CONNECTIONS=8
short_chat_kwargs=${TARGET_CHAT_TEMPLATE_KWARGS_JSON:-}
short_chat_kwargs=${short_chat_kwargs//[[:space:]]/}
if [[ "${CTX:-131072}" == "65536" && "${NEMOTRON_MTP_TOKENS:-0}" == "4" && "${NEMOTRON_EVAL_SHORT_CONCURRENCY:-32}" == "32" && "$short_chat_kwargs" == *'"enable_thinking":false'* ]]; then
  case "${DFM_EVALS_SUITE:-}" in
    nemotron_mimir_comparison|apertus_checkpoint_core)
      if [[ -z "${DFM_EVALS_CLIENT_SCRIPT:-}" ]]; then
        source "$ROOT/artifacts/training/nemotron-super-r5-launch-20260914/optimized-eval-mtp4-c32/environment.sh"
        export DFM_EVALS_SHORT_TASK_CONNECTIONS=32
        echo "Short eval concurrency: client 32 for selected tasks; server max_num_seqs 32"
      fi
      ;;
  esac
fi
export UV_CACHE_DIR=$ROOT/.cache/uv
exec "$ROOT/bin/uv" run --offline --no-project --python /usr/bin/python3.11 python "$ROOT/dfm-evals/lumi/nemotron_super_cache.py"
