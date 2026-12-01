#!/usr/bin/env bash
set -euo pipefail
learning_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$learning_dir/../.."
export MAX_JOBS="${MAX_JOBS:-1}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
learning_env="${SIMULATION_ENV:-$HOME/tools/3dgrut/.venv}"
command_name="${1:?Use prepare, collect, dagger, status, review, recovery-check, train, evaluate, or report}"
shift
case "$command_name" in
  prepare|collect|train|evaluate|report|status|dagger) learning_script="$command_name.py";;
  review) learning_script=review_dataset.py;;
  recovery-check) learning_script=recovery_check.py;;
  *) echo 'Use prepare, collect, dagger, status, review, recovery-check, train, evaluate, or report' >&2; exit 2;;
esac
if [[ -f "$learning_env/bin/activate" ]]; then
  source "$learning_env/bin/activate"
  exec python "$learning_dir/$learning_script" "$@"
elif command -v conda >/dev/null 2>&1; then
  if [[ -n "${SIMULATION_ENV:-}" ]]; then
    exec conda run --no-capture-output --prefix "$learning_env" python "$learning_dir/$learning_script" "$@"
  fi
  exec conda run --no-capture-output -n 3dgrut python "$learning_dir/$learning_script" "$@"
else
  echo 'Set SIMULATION_ENV to a 3DGUT virtualenv, or put Conda on PATH and select its environment.' >&2
  exit 1
fi
