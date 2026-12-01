#!/usr/bin/env bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1 RUN_S3_PREFIX="$1"
export HF_HOME=/opt/dlami/nvme/medchem-gepa-hf
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd /opt/medchem-gepa-strategy
mkdir -p results
finish() {
    status=$?
    trap - EXIT
    printf '%s\n' "$status" > results/driver-exit-code.txt
    aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors || true
    python3 secure_results.py "$RUN_S3_PREFIX" > results/archive.log 2>&1 || true
    aws s3 cp results/archive.log "$RUN_S3_PREFIX/results/archive.log" --only-show-errors || true
    shutdown -h +1
    exit "$status"
}
trap finish EXIT
python3 - <<'PY'
import hashlib,json,time
from pathlib import Path
for name,h in json.loads(Path('source-checksums.json').read_text()).items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
timer=dict(line.split('=',1) for line in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
assert timer['MODE']=='poweroff' and 3600<int(timer['USEC'])/1e6-time.time()<9*3600
Path('results/shutdown-timer.json').write_text(json.dumps(timer))
PY
nvidia-smi > results/nvidia-smi.txt
python3 -m pip install --quiet uv==0.9.7
python3 -m uv python install 3.11
python3 -m uv venv --python 3.11 /opt/medchem-gepa-venv
python3 -m uv pip install --python /opt/medchem-gepa-venv/bin/python torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python3 -m uv pip install --python /opt/medchem-gepa-venv/bin/python -r source/requirements.txt boto3==1.42.0
export PATH=/opt/medchem-gepa-venv/bin:$PATH
python -B source/test_environment.py > results/environment-test.log 2>&1
remaining_seconds=$(python - <<'PY'
import time
from pathlib import Path
timer=dict(line.split('=',1) for line in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
print(int(int(timer['USEC'])/1e6-time.time()-900))
PY
)
timeout --signal=TERM --kill-after=120 "$remaining_seconds" python -u -B source/worker.py --root /opt/medchem-gepa-strategy --prefix "$RUN_S3_PREFIX" > results/worker.log 2>&1
