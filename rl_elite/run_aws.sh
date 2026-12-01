#!/usr/bin/env bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1
export RUN_S3_PREFIX="$1"
export HF_HOME=/opt/dlami/nvme/medchem-elite-hf
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /opt/medchem-elite
mkdir -p results
finish() {
    status=$?
    trap - EXIT
    printf '%s\n' "$status" > results/driver-exit-code.txt
    aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors || true
    exit "$status"
}
trap finish EXIT
test -d /opt/dlami/nvme
cat /run/systemd/shutdown/scheduled > results/shutdown-timer.txt
nvidia-smi > results/nvidia-smi.txt
df -h / /opt/dlami/nvme > results/storage.txt
python3 -m pip install --quiet uv==0.9.7
python3 -m uv python install 3.11
python3 -m uv venv --python 3.11 /opt/medchem-elite-venv
python3 -m uv pip install --python /opt/medchem-elite-venv/bin/python torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python3 -m uv pip install --python /opt/medchem-elite-venv/bin/python -r rl_elite/requirements.txt
export PATH=/opt/medchem-elite-venv/bin:$PATH
python -c 'import importlib.metadata; print("\n".join(sorted(d.metadata["Name"]+"=="+d.version for d in importlib.metadata.distributions())))' > results/package-versions.txt
python -B rl_elite/test_environment.py > results/environment-tests.log 2>&1
python -B rl_elite/test_gradients.py > results/gradient-tests.log 2>&1
sha256sum rl_elite/*.py rl_elite/requirements.txt rl_elite/model.json rl_elite/panel/manifest.json > results/executed-sources.sha256
aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors
timeout --signal=TERM --kill-after=120 25200 python -u -B rl_elite/train.py --output results --groups 25 --group-size 8 --eval-repeats 20 --wall-hours 6.5 > results/train.log 2>&1
python -B rl_elite/report.py results > results/report.log 2>&1
aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors
