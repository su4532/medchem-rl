#!/usr/bin/env bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1 RUN_S3_PREFIX="$1"
export HF_HOME=/opt/dlami/nvme/medchem-resume-hf
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PATH=/opt/medchem-resume-venv/bin:$PATH
cd /opt/medchem-rl-resume
finish() {
    status=$?
    trap - EXIT
    printf '%s\n' "$status" > results/driver-exit-code.txt
    aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors || true
    aws s3 sync training/ "$RUN_S3_PREFIX/training/results/" --only-show-errors || true
    python secure_results.py "$RUN_S3_PREFIX" > results/archive.log 2>&1 || true
    aws s3 cp results/archive.log "$RUN_S3_PREFIX/results/archive.log" --only-show-errors || true
    shutdown -h +1
    exit "$status"
}
trap finish EXIT
python - <<'VERIFY'
import hashlib,json,time
from pathlib import Path
for name,h in json.loads(Path('source-checksums.json').read_text()).items():
 assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
rows=[json.loads(s) for s in Path('results/diagnosis.jsonl').read_text().splitlines()]
assert rows[-1]['event']=='complete' and rows[-1]['status']=='passed'
assert json.loads(Path('training/checkpoint/metadata.json').read_text())['completed_groups']==29
VERIFY
aws s3 cp s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-elite3x-8b-20261126-v3/results/checkpoint/adapter/ original-adapter/ --recursive --only-show-errors
aws s3 cp s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-elite-recovery-rl-gepa-20261126-v2/training/results/train/ training/train/ --recursive --exclude '*' --include '*/metrics.json' --only-show-errors
python - <<'VERIFY'
import hashlib,json
from pathlib import Path
assert hashlib.sha256(Path('original-adapter/adapter_model.safetensors').read_bytes()).hexdigest()=='e4559bc12339fa2a44076680a6770b5172d9b15ebd5ac069716010378b38826a'
metrics=[json.loads(p.read_text()) for p in Path('training/train').glob('group-*/metrics.json')]
assert sorted(m['group'] for m in metrics)==[25,26,27,28]
assert sum(m['optimizer_step'] for m in metrics)==3
VERIFY
for name in environment gradients precision matched_precision; do
    python -B "source/test_${name}.py" > "results/${name}-tests.log" 2>&1
done
python -c 'import importlib.metadata; print("\n".join(sorted(d.metadata["Name"]+"=="+d.version for d in importlib.metadata.distributions())))' > results/package-versions.txt
aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors
remaining_seconds=$(python - <<'VERIFY'
import time
from pathlib import Path
timer=dict(line.split('=',1) for line in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
remaining=int(int(timer['USEC'])/1e6-time.time()-900)
assert remaining>1800
print(remaining)
VERIFY
)
timeout --signal=TERM --kill-after=120 "$remaining_seconds" python -u -B source/worker.py --root /opt/medchem-rl-resume --prefix "$RUN_S3_PREFIX" > results/worker.log 2>&1
