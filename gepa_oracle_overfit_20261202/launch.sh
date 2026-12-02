#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repository_dir="$(dirname -- "$experiment_dir")"
project_dir="$(dirname -- "$repository_dir")"
coordinator_python="${MEDCHEM_CODEX_PYTHON:-$project_dir/pilot/.venv/bin/python}"
export MEDCHEM_TINKER_PYTHON="${MEDCHEM_TINKER_PYTHON:-$project_dir/.venv-tinker/bin/python}"
state_dir="${MEDCHEM_GEPA_STATE_DIR:-$project_dir/.benchmark-codex-state/gepa-oracle-overfit-20261202}"
run_dir="${MEDCHEM_GEPA_RUN_DIR:-$project_dir/gepa-elite-recall-runs/oracle-overfit-20261202}"
command="${1:-preflight}"
cd -- "$repository_dir"
case "$command" in
  preflight)
    exec "$coordinator_python" -B "$experiment_dir/source/run.py" preflight
    ;;
  check)
    "$coordinator_python" -B -m unittest discover -s "$experiment_dir/source" -p test_experiment.py -v
    "$coordinator_python" -B -m unittest discover -s "$experiment_dir/source" -p test_oracle.py -v
    "$MEDCHEM_TINKER_PYTHON" -B -m unittest discover -s "$experiment_dir/source" -p test_renderer.py -v
    command=wire-audit
    ;;
  search|test|wire-audit)
    ;;
  *)
    printf 'Usage: %s [preflight|check|wire-audit|search|test]\n' "$0" >&2
    exit 2
    ;;
esac
exec "$coordinator_python" -B "$repository_dir/harness/isolated_codex.py" \
  --state-dir "$state_dir" --exclude-instructions --freeze-config -- \
  "$coordinator_python" -B "$experiment_dir/source/run.py" "$command" --run-dir "$run_dir"
