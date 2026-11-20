#!/usr/bin/env bash
# Resume an interrupted initialization, before any model response.
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1
export HF_HOME=/opt/dlami/nvme/medchem-hf-clean
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export RUN_S3_PREFIX="$1"
export PATH=/opt/medchem-size-venv/bin:$PATH
cd /opt/medchem-size-check
test ! -e results/qwen32b/traversal/rollouts.jsonl
if pgrep -f '^python -B rl_smoke/rollout_size_check.py' >/dev/null; then
  echo 'A rollout process is still active; refusing duplicate run.' >&2
  exit 1
fi
if [ ! -d results/initial-load-attempt ]; then
  mkdir results/initial-load-attempt
  mv results/qwen32b results/qwen32b.log results/initial-load-attempt/
fi
echo 'Using a fresh cache on the instance-local SSD; no root-disk weight reads.'
aws s3 cp "$RUN_S3_PREFIX/patches/rollout_size_check.py" rl_smoke/rollout_size_check.py --only-show-errors
sync_results() { aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors; }
trap sync_results EXIT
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
