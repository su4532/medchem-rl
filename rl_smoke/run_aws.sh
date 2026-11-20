#!/usr/bin/env bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1
export HF_HOME=/opt/medchem-rl-cache/huggingface
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export RUN_S3_PREFIX="$1"
TASK_DIR=/opt/medchem-rl-smoke
cd "$TASK_DIR"
mkdir -p results
sync_results() { aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors || true; }
trap sync_results EXIT
python3 -m pip install --quiet uv==0.9.7
python3 -m uv python install 3.11
python3 -m uv venv --python 3.11 /opt/medchem-rl-venv
python3 -m uv pip install --python /opt/medchem-rl-venv/bin/python torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python3 -m uv pip install --python /opt/medchem-rl-venv/bin/python -r rl_smoke/requirements.txt
export PATH=/opt/medchem-rl-venv/bin:$PATH
python - <<'PY'
import torch
print('CUDA',torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),flush=True)
x=torch.randn(64,64,device='cuda',dtype=torch.bfloat16,requires_grad=True)
(x@x.T).float().square().mean().backward()
assert torch.isfinite(x.grad).all() and x.grad.abs().sum()>0
print('CUDA BF16 forward/backward passed',flush=True)
PY
python -B rl_smoke/test_environment.py 2>&1 | tee results/controller-tests.log
python -B rl_smoke/train.py --output results/traversal --steps 6 2>&1 | tee results/traversal.log
sync_results
python -B rl_smoke/train.py --output results/contacts --mode contacts --steps 2 --adapter results/traversal/adapter 2>&1 | tee results/contacts.log
python -c 'import importlib.metadata; print("\n".join(sorted(d.metadata["Name"]+"=="+d.version for d in importlib.metadata.distributions())))' > results/pip-freeze.txt
sync_results
