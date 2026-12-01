#!/usr/bin/env bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1
export HF_HOME=/opt/dlami/nvme/medchem-resume-hf
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd /opt/medchem-rl-resume
mkdir -p results training
finish() {
    status=$?
    trap - EXIT
    printf '%s\n' "$status" > results/diagnosis-exit-code.txt
    aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors || true
    if [ "$status" -ne 0 ]; then shutdown -h +1; fi
    exit "$status"
}
trap finish EXIT
cat /run/systemd/shutdown/scheduled > results/shutdown-timer.txt
nvidia-smi > results/nvidia-smi.txt
python3 - <<'VERIFY'
import json,hashlib,time
from pathlib import Path
timer=dict(x.split('=',1) for x in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
assert timer['MODE']=='poweroff' and int(timer['USEC'])/1e6-time.time()>3600
for name,h in json.loads(Path('diagnosis-checksums.json').read_text()).items():
 assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
VERIFY
python3 -m pip install --quiet uv==0.9.7
python3 -m uv python install 3.11
python3 -m uv venv --python 3.11 /opt/medchem-resume-venv
python3 -m uv pip install --python /opt/medchem-resume-venv/bin/python torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python3 -m uv pip install --python /opt/medchem-resume-venv/bin/python -r source/requirements.txt boto3==1.42.0
export PATH=/opt/medchem-resume-venv/bin:$PATH
aws s3 cp "$PARENT_S3_PREFIX/training/results/checkpoint/" training/checkpoint/ --recursive --only-show-errors
python -u diagnose_gpu.py > results/diagnosis.log 2>&1
