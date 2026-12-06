#!/bin/bash
#SBATCH --job-name=medchem-qwen-bench
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%j.log
set -euo pipefail
export HF_HOME="$PWD/model-cache"
export UV_CACHE_DIR="$PWD/uv-cache"
export PYTHONDONTWRITEBYTECODE=1
date -u
nvidia-smi
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0'
uv pip install --python .venv/bin/python -r rl_elite_batched/requirements.txt
.venv/bin/python -u benchmark.py
