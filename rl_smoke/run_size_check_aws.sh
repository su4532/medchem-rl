#!/usr/bin/env bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1
mountpoint -q /opt/dlami/nvme
export HF_HOME=/opt/dlami/nvme/medchem-size-cache/huggingface
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export RUN_S3_PREFIX="$1"
cd /opt/medchem-size-check
mkdir -p results
sync_results() { aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors; }
trap sync_results EXIT
python3 -m pip install --quiet uv==0.9.7
python3 -m uv python install 3.11
python3 -m uv venv --python 3.11 /opt/medchem-size-venv
python3 -m uv pip install --python /opt/medchem-size-venv/bin/python torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python3 -m uv pip install --python /opt/medchem-size-venv/bin/python -r rl_smoke/requirements.txt
export PATH=/opt/medchem-size-venv/bin:$PATH
python -B rl_smoke/test_environment.py > results/controller-tests.log 2>&1
for model in qwen32b qwen4b; do
  python -B rl_smoke/rollout_size_check.py --model "$model" --output "results/$model/traversal" > "results/$model.log" 2>&1 &
  rollout_pid=$!
  while kill -0 "$rollout_pid" 2>/dev/null; do
    sync_results
    sleep 30
  done
  wait "$rollout_pid"
  python -B rl_smoke/audit_size_check.py "results/$model/traversal" --output "results/$model/replay-audit.json"
  python -B rl_smoke/audit_token_traces.py "results/$model/traversal" --output "results/$model/token-audit.json"
  sync_results
done
sha256sum rl_smoke/rollout_size_check.py rl_smoke/train.py rl_smoke/environment.py rl_smoke/prompts/explicit-v3.txt harness/menu.py pilot/medchem_env/runtime.py > results/executed-code.sha256
python -c 'import importlib.metadata; print("\n".join(sorted(d.metadata["Name"]+"=="+d.version for d in importlib.metadata.distributions())))' > results/package-versions.txt
sync_results
