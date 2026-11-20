#!/bin/bash
#SBATCH --job-name=medchem-code-setup
#SBATCH --account=stf
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=deploy/hyak-20261118/slurm-%j.log
set -euo pipefail
cd /gscratch/scrubbed/dlin26/medchem-rl
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.runtime-python"
export XDG_CACHE_HOME="$PWD/.cache"
export TMPDIR="$PWD/.runtime-tmp"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$UV_CACHE_DIR"
hostname
date -u
if ! test -x .venv-hyak/bin/python; then
    uv venv --python 3.11 .venv-hyak
fi
uv pip install --python .venv-hyak/bin/python -r deploy/hyak-20261118/requirements.txt
.venv-hyak/bin/python deploy/hyak-20261118/prepare_inputs.py
.venv-hyak/bin/python deploy/hyak-20261118/validate_runtime.py
date -u
