#!/usr/bin/env bash
set -euo pipefail
learning_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$learning_dir/../.."
export MAX_JOBS="${MAX_JOBS:-1}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source "${SIMULATION_ENV:-$HOME/tools/3dgrut/.venv}/bin/activate"
command_name="${1:?Use prepare, collect, status, review, recovery-check, train, evaluate, or report}"
shift
case "$command_name" in
  prepare|collect|train|evaluate|report|status) learning_script="$command_name.py";;
  review) learning_script=review_dataset.py;;
  recovery-check) learning_script=recovery_check.py;;
  *) echo 'Use prepare, collect, status, review, recovery-check, train, evaluate, or report' >&2; exit 2;;
esac
exec python "$learning_dir/$learning_script" "$@"
