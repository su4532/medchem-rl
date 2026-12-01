#!/usr/bin/env bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1
export PAIR_S3_PREFIX="$1" PAIR_PRECISION="$2" RUN_S3_PREFIX="$1/$2"
export HF_HOME=/opt/dlami/nvme/medchem-precision-pair-hf
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd /opt/medchem-precision-pair
mkdir -p results
monitor_pid=''
finish() {
    status=$?
    trap - EXIT
    if [ -n "$monitor_pid" ]; then
        kill "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
    fi
    printf '%s\n' "$status" > results/driver-exit-code.txt
    aws s3 sync results/ "$RUN_S3_PREFIX/results/" --exclude 'training/checkpoint.previous/*' --exclude 'training/latest-checkpoint.tar' --only-show-errors || true
    if [ -f setup.ok ]; then
        python archive.py "$RUN_S3_PREFIX" > results/archive.log 2>&1 || true
        aws s3 cp results/archive.log "$RUN_S3_PREFIX/results/archive.log" --only-show-errors || true
    fi
    shutdown -h +1
    exit "$status"
}
trap finish EXIT
cat /run/systemd/shutdown/scheduled > results/shutdown-timer.txt
nvidia-smi > results/nvidia-smi.txt
aws s3 cp "$PAIR_S3_PREFIX/inputs/initial-checkpoint/" initial-checkpoint/ --recursive --only-show-errors
aws s3 cp s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-elite3x-8b-20261126-v3/results/checkpoint/adapter/ original-adapter/ --recursive --only-show-errors
python3 - <<'PY'
import hashlib,json,time
from pathlib import Path
timer=dict(line.split('=',1) for line in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
assert timer['MODE']=='poweroff' and int(timer['USEC'])/1e6-time.time()>7200
for name,sha in json.loads(Path('frozen-source-checksums.json').read_text()).items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,name
for name,sha in json.loads(Path('initial-checksums.json').read_text()).items():
    assert hashlib.sha256((Path('initial-checkpoint')/name).read_bytes()).hexdigest()==sha,name
assert hashlib.sha256(Path('original-adapter/adapter_model.safetensors').read_bytes()).hexdigest()=='e4559bc12339fa2a44076680a6770b5172d9b15ebd5ac069716010378b38826a'
PY
python3 -m pip install --quiet uv==0.9.7
python3 -m uv python install 3.11
python3 -m uv venv --python 3.11 /opt/medchem-precision-pair-venv
python3 -m uv pip install --python /opt/medchem-precision-pair-venv/bin/python torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python3 -m uv pip install --python /opt/medchem-precision-pair-venv/bin/python -r source/requirements.txt boto3==1.42.0
export PATH=/opt/medchem-precision-pair-venv/bin:$PATH
python -B source/test_environment.py > results/environment-tests.log 2>&1
python -B source/test_gradients.py > results/gradient-tests.log 2>&1
python -B test_pair.py > results/precision-checkpoint-tests.log 2>&1
touch setup.ok
# Recover only this precision branch, with an embedded integrity manifest.
if aws s3api head-object --bucket claude-gpu-jobs-262325793786-us-east-1 --key "${RUN_S3_PREFIX#s3://claude-gpu-jobs-262325793786-us-east-1/}/checkpoints/latest.tar" > /dev/null 2>&1; then
    mkdir -p results/training
    aws s3 cp "$RUN_S3_PREFIX/checkpoints/latest.tar" restore.tar --only-show-errors
    tar -xf restore.tar -C results/training
    aws s3 sync "$RUN_S3_PREFIX/results/training/" results/training/ --exclude 'checkpoint/*' --exclude 'checkpoint.previous/*' --only-show-errors
fi
python -u monitor.py > monitor.log 2>&1 &
monitor_pid=$!
# The live shutdown timer is the sole runtime deadline; no fixed launch-time timeout.
python -u -B train_pair.py --precision "$PAIR_PRECISION" > results/worker.log 2>&1
aws s3 sync results/ "$RUN_S3_PREFIX/results/" --exclude 'training/checkpoint.previous/*' --exclude 'training/latest-checkpoint.tar' --only-show-errors
python -u -B analyze_pair.py > results/analysis.log 2>&1
