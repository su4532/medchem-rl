#!/usr/bin/env bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1 RUN_S3_PREFIX="$1"
export HF_HOME=/opt/dlami/nvme/medchem-followup-hf
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH=/opt/medchem-followup-venv/bin:$PATH
cd /opt/medchem-rl-followup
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
python - <<'PY'
import hashlib,json,time
from pathlib import Path
timer=dict(x.split('=',1) for x in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
assert timer['MODE']=='poweroff' and int(timer['USEC'])/1e6-time.time()>3600
for name,h in json.loads(Path('source-checksums-v2.json').read_text()).items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
assert not Path('training/experiment.json').exists()
assert json.loads(Path('training/checkpoint/metadata.json').read_text())['completed_groups']==25
print('New preflight source hashes verified; parent checkpoint remains unchanged')
PY
python -B source_v2/test_environment.py > results/environment-tests-v2.log 2>&1
python -B source_v2/test_gradients.py > results/gradient-tests-v2.log 2>&1
python -B source_v2/test_precision.py > results/precision-tests-v2.log 2>&1
cat /run/systemd/shutdown/scheduled > results/shutdown-timer-v2.txt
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
timeout --signal=TERM --kill-after=120 "$remaining_seconds" python -u -B source_v2/worker.py --root /opt/medchem-rl-followup --prefix "$RUN_S3_PREFIX" > results/worker-v2.log 2>&1
