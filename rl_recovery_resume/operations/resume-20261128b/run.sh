#!/usr/bin/env bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1 RUN_S3_PREFIX="$1"
export HF_HOME=/opt/dlami/nvme/medchem-resume-hf
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd /opt/medchem-rl-resume
mkdir -p results
scheduler_pid=''
finish() {
    status=$?
    trap - EXIT
    if [ -n "$scheduler_pid" ]; then
        kill "$scheduler_pid" 2>/dev/null || true
        wait "$scheduler_pid" 2>/dev/null || true
    fi
    printf '%s\n' "$status" > results/driver-exit-code.txt
    aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors || true
    if [ -f restored.ok ]; then
        aws s3 sync training/ "$RUN_S3_PREFIX/training/results/" --only-show-errors || true
        python secure_results.py "$RUN_S3_PREFIX" > results/archive.log 2>&1 || true
        aws s3 cp results/archive.log "$RUN_S3_PREFIX/results/archive.log" --only-show-errors || true
    fi
    shutdown -h +1
    exit "$status"
}
trap finish EXIT
cat /run/systemd/shutdown/scheduled > results/restart-shutdown-timer.txt
nvidia-smi > results/restart-nvidia-smi.txt
aws s3 cp "$RUN_S3_PREFIX/resumptions/20261128/previous-snapshot.tar.gz" previous-snapshot.tar.gz --only-show-errors
python3 - <<'PY'
import hashlib
from pathlib import Path
h=hashlib.sha256()
with Path('previous-snapshot.tar.gz').open('rb') as f:
    for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
assert h.hexdigest()=='c41ef07839ae84652477102da953be34548970edf1ce0c384583f7efb5818e5c'
PY
tar -xzf previous-snapshot.tar.gz
python3 - <<'PY'
import hashlib,json,time
from pathlib import Path
timer=dict(line.split('=',1) for line in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
assert timer['MODE']=='poweroff' and int(timer['USEC'])/1e6-time.time()>3600
for name,info in json.loads(Path('SNAPSHOT_MANIFEST.json').read_text()).items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==info['sha256'],name
for name,h in json.loads(Path('source-checksums.json').read_text()).items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
metadata=json.loads(Path('training/checkpoint/metadata.json').read_text())
assert metadata==dict(completed_groups=47,adapter_sha256='53985ba3d81076ac9e2b0378a06bb24f07f5c4ffd29bdbd3a18202a53e48dc5c')
metrics=[json.loads(p.read_text()) for p in Path('training/train').glob('group-*/metrics.json')]
assert sum(m['optimizer_step'] for m in metrics if m['group']<47)==20
archive=Path('results/previous-attempt-20261128b');archive.mkdir(exist_ok=True)
for name in ['driver-exit-code.txt','worker.log','run-setup.log','archive.log','status-monitor.log']:
    p=Path('results')/name
    if p.exists():p.rename(archive/name)
Path('restored.ok').write_text('Verified previous snapshot, sources, checkpoint and optimizer-update count.\n')
PY
python3 -m pip install --quiet uv==0.9.7
python3 -m uv python install 3.11
python3 -m uv venv --python 3.11 /opt/medchem-resume-venv
python3 -m uv pip install --python /opt/medchem-resume-venv/bin/python torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python3 -m uv pip install --python /opt/medchem-resume-venv/bin/python -r source/requirements.txt boto3==1.42.0
export PATH=/opt/medchem-resume-venv/bin:$PATH
for name in environment gradients precision matched_precision; do
    python -B "source/test_${name}.py" > "results/restart-${name}-tests.log" 2>&1
done
remaining_seconds=$(python - <<'PY'
import time
from pathlib import Path
timer=dict(line.split('=',1) for line in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
print(int(int(timer['USEC'])/1e6-time.time()-900))
PY
)
python -u operations/resume-20261128b/autonomous_schedule.py "$RUN_S3_PREFIX" > results/autonomous-schedule.log 2>&1 &
scheduler_pid=$!
timeout --signal=TERM --kill-after=120 "$remaining_seconds" python -u -B operations/resume-20261128b/worker_observed.py --root /opt/medchem-rl-resume --prefix "$RUN_S3_PREFIX" > results/worker.log 2>&1

wait "$scheduler_pid"
scheduler_pid=''
