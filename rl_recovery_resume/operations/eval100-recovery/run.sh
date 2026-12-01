#!/usr/bin/env bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1 RUN_S3_PREFIX="$1"
export HF_HOME=/opt/dlami/nvme/medchem-eval100-hf
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd /opt/medchem-rl-eval100
mkdir -p results
finish() {
    status=$?
    trap - EXIT
    printf '%s\n' "$status" > results/driver-exit-code.txt
    aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors || true
    if [ -f setup.ok ]; then
        python secure_results.py "$RUN_S3_PREFIX" > results/archive.log 2>&1 || true
        aws s3 cp results/archive.log "$RUN_S3_PREFIX/results/archive.log" --only-show-errors || true
    fi
    shutdown -h +2
    exit "$status"
}
trap finish EXIT
cat /run/systemd/shutdown/scheduled > results/shutdown-timer.txt
nvidia-smi > results/nvidia-smi.txt
python3 - <<'PY'
import time
from pathlib import Path
timer=dict(x.split('=',1) for x in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
assert timer['MODE']=='poweroff' and 5400<int(timer['USEC'])/1e6-time.time()<7500
PY
aws s3 cp s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-elite3x-8b-20261126-v3/results/checkpoint/adapter/ original-adapter/ --recursive --only-show-errors
aws s3 cp s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-rl-resume-20261127-v3/training/results/snapshots/updates-100/ training/snapshots/updates-100/ --recursive --only-show-errors
python3 -m pip install --quiet uv==0.9.7
python3 -m uv python install 3.11
python3 -m uv venv --python 3.11 /opt/medchem-eval100-venv
python3 -m uv pip install --python /opt/medchem-eval100-venv/bin/python torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python3 -m uv pip install --python /opt/medchem-eval100-venv/bin/python -r source/requirements.txt boto3==1.42.0
export PATH=/opt/medchem-eval100-venv/bin:$PATH
touch setup.ok
# The live system shutdown timer is the only runtime deadline. There is no
# second launch-time countdown that could silently ignore an authorized extension.
python -u -B operations/eval100-recovery/evaluate_only.py > results/worker.log 2>&1
