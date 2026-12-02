#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MEDCHEM_GEPA_RUN_DIR="${MEDCHEM_GEPA_RUN_DIR:-$(dirname -- "$(dirname -- "$experiment_dir")")/gepa-elite-recall-runs/5rounds-20261202-v2}"
project_dir="$(dirname -- "$(dirname -- "$experiment_dir")")"
coordinator_python="${MEDCHEM_CODEX_PYTHON:-$project_dir/pilot/.venv/bin/python}"
exec "$coordinator_python" -B "$experiment_dir/source/drive.py" --run-dir "$MEDCHEM_GEPA_RUN_DIR"
