#!/usr/bin/env bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1
export HF_HOME=/opt/medchem-rl-cache/huggingface
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export RUN_S3_PREFIX="$1"
cd /opt/medchem-rl-smoke
mkdir -p results policies
trap 'aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors' EXIT
python3 -m pip install --quiet uv==0.9.7
python3 -m uv python install 3.11
python3 -m uv venv --python 3.11 /opt/medchem-rl-venv
python3 -m uv pip install --python /opt/medchem-rl-venv/bin/python torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python3 -m uv pip install --python /opt/medchem-rl-venv/bin/python -r rl_smoke/requirements.txt
export PATH=/opt/medchem-rl-venv/bin:$PATH
baseline=s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-qwen3-thinking-stop-20261030-v2/results/traversal
for policy in checkpoint-1 checkpoint-2 adapter; do
  mkdir -p "policies/$policy"
  for file in adapter_config.json adapter_model.safetensors; do
    aws s3 cp "$baseline/$policy/$file" "policies/$policy/$file" --only-show-errors
  done
done
python -B rl_smoke/test_environment.py > results/controller-tests.log 2>&1
python -B rl_smoke/rollout_prompt_check.py --output results/check --policies policies > results/rollouts.log 2>&1
python -B rl_smoke/audit_prompt_check.py results/check/traversal results/check/contacts --output results/replay-audit.json
python -B rl_smoke/audit_token_traces.py results/check/traversal results/check/contacts --output results/token-audit.json
sha256sum rl_smoke/rollout_prompt_check.py rl_smoke/train.py rl_smoke/environment.py rl_smoke/prompts/explicit-v3.txt harness/menu.py pilot/medchem_env/runtime.py > results/executed-code.sha256
python -c 'import importlib.metadata; print("\n".join(sorted(d.metadata["Name"]+"=="+d.version for d in importlib.metadata.distributions())))' > results/package-versions.txt
aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors
