#!/usr/bin/env bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1 RUN_S3_PREFIX="$1"
export HF_HOME=/opt/dlami/nvme/medchem-followup-hf
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /opt/medchem-rl-recovery
mkdir -p results training
finish() {
    status=$?
    trap - EXIT
    printf '%s\n' "$status" > results/driver-exit-code-v2.txt
    aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors || true
    aws s3 sync training/ "$RUN_S3_PREFIX/training/results/" --only-show-errors || true
    python3 secure_results_v2.py "$RUN_S3_PREFIX" > results/archive-v2.log 2>&1 || true
    aws s3 cp results/archive-v2.log "$RUN_S3_PREFIX/results/archive-v2.log" --only-show-errors || true
    shutdown -h +1
    exit "$status"
}
trap finish EXIT
test -d /opt/dlami/nvme
mkdir -p results/validation-attempt-1
for name in setup.log environment-tests.log gradient-tests.log package-versions.txt driver-exit-code.txt archive.log; do
    aws s3 cp "$RUN_S3_PREFIX/results/$name" "results/validation-attempt-1/$name" --only-show-errors
done
cat /run/systemd/shutdown/scheduled > results/shutdown-timer.txt
nvidia-smi > results/nvidia-smi.txt
df -h / /opt/dlami/nvme > results/storage.txt
python3 - <<'PY'
import hashlib,json,time
from pathlib import Path
timer=dict(x.split('=',1) for x in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
assert timer['MODE']=='poweroff' and int(timer['USEC'])/1e6-time.time()>3600
for name,h in json.loads(Path('source-checksums-v2.json').read_text()).items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
print('Frozen source hashes verified')
PY
python3 -m pip install --quiet uv==0.9.7
python3 -m uv python install 3.11
python3 -m uv venv --python 3.11 /opt/medchem-followup-venv
python3 -m uv pip install --python /opt/medchem-followup-venv/bin/python torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python3 -m uv pip install --python /opt/medchem-followup-venv/bin/python -r source_v2/requirements.txt boto3==1.42.0
export PATH=/opt/medchem-followup-venv/bin:$PATH
python -c 'import importlib.metadata; print("\n".join(sorted(d.metadata["Name"]+"=="+d.version for d in importlib.metadata.distributions())))' > results/package-versions.txt
aws s3 cp s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-elite3x-8b-20261126-v3/results/checkpoint/ training/checkpoint/ --recursive --only-show-errors
python - <<'PY'
import hashlib,json,shutil
from pathlib import Path
for name,meta in json.loads(Path('parent-checksums.json').read_text()).items():
    p=Path('training/checkpoint')/name
    assert p.stat().st_size==meta['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==meta['sha256'],name
assert json.loads(Path('training/checkpoint/metadata.json').read_text())['completed_groups']==25
shutil.copytree('training/checkpoint/adapter','original-adapter')
print('Parent adapter and optimizer checkpoint verified')
PY
python -B source_v2/test_environment.py > results/environment-tests.log 2>&1
python -B source_v2/test_gradients.py > results/gradient-tests.log 2>&1
python -B source_v2/test_precision.py > results/precision-tests.log 2>&1
aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors
remaining_seconds=$(python - <<'PY'
import time
from pathlib import Path
timer=dict(line.split('=',1) for line in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
remaining=int(int(timer['USEC'])/1e6-time.time()-900)
assert remaining>900
print(remaining)
PY
)
timeout --signal=TERM --kill-after=120 "$remaining_seconds" python -u -B source_v2/worker.py --root /opt/medchem-rl-recovery --prefix "$RUN_S3_PREFIX" > results/worker-v2.log 2>&1
