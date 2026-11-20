#!/usr/bin/env bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1
export HF_HOME=/opt/medchem-rl-cache/huggingface
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export RUN_S3_PREFIX="$1"
cd /opt/medchem-rl-smoke
mkdir -p results
trap 'aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors' EXIT
python3 -m pip install --quiet uv==0.9.7
python3 -m uv python install 3.11
python3 -m uv venv --python 3.11 /opt/medchem-rl-venv
python3 -m uv pip install --python /opt/medchem-rl-venv/bin/python torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python3 -m uv pip install --python /opt/medchem-rl-venv/bin/python -r rl_smoke/requirements.txt
export PATH=/opt/medchem-rl-venv/bin:$PATH
python -B rl_smoke/test_environment.py > results/controller-tests.log 2>&1
python -B rl_smoke/stop_probe.py --output results/stop-probe > results/stop-probe.log 2>&1
aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors
python -B rl_smoke/train.py --output results/traversal --steps 3 --seeds 1 > results/traversal.log 2>&1
aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors
python -B rl_smoke/train.py --output results/contacts --mode contacts --steps 1 --seeds 1 --adapter results/traversal/adapter > results/contacts.log 2>&1
python -B rl_smoke/audit_results.py results/traversal results/contacts --output results/replay-audit.json
sha256sum rl_smoke/train.py rl_smoke/environment.py harness/menu.py pilot/medchem_env/runtime.py > results/executed-code.sha256
python -c 'import importlib.metadata; print("\n".join(sorted(d.metadata["Name"]+"=="+d.version for d in importlib.metadata.distributions())))' > results/package-versions.txt
aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors
