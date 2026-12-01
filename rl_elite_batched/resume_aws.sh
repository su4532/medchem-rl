#!/usr/bin/env bash
# Operational continuation only; the frozen trainer and arguments are unchanged.
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1
export RUN_S3_PREFIX="$1"
export HF_HOME=/opt/dlami/nvme/medchem-elite-hf
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH=/opt/medchem-elite-venv/bin:$PATH
cd /opt/medchem-elite-batched

remaining_seconds=$(python - <<'PY'
import datetime, hashlib, json, time
from pathlib import Path
for proc in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        args = proc.read_bytes().split(bytes([0]))
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    if args and b'python' in args[0] and any(a.endswith(b'rl_elite_batched/train.py') for a in args[1:]):
        raise SystemExit('A trainer is still running; refusing duplicate work')
experiment = json.loads(Path('results/experiment.json').read_text())
for name, expected in experiment['sources'].items():
    assert hashlib.sha256((Path('rl_elite_batched')/name).read_bytes()).hexdigest() == expected, name
timer = dict(line.split('=', 1) for line in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
deadline = int(timer['USEC'])/1e6
remaining = int(deadline-time.time()-600)
assert timer['MODE'] == 'poweroff' and remaining > 600
checkpoint_path = Path('results/checkpoint/metadata.json')
if not checkpoint_path.exists():
    checkpoint_path = Path('results/checkpoint.previous/metadata.json')
checkpoint = json.loads(checkpoint_path.read_text())
record = dict(event='resume', attempt=1, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              checkpoint=checkpoint, parent_timeout_seconds=remaining,
              shutdown_utc=datetime.datetime.fromtimestamp(deadline, datetime.timezone.utc).isoformat(),
              frozen_sources_verified=True)
Path('results/resume-1-start.json').write_text(json.dumps(record, indent=2)+'\n')
with Path('results/train.log').open('a') as out:
    out.write(json.dumps(record)+'\n')
print(remaining)
PY
)

if [[ -f results/interruption.json ]]; then
    cp -p results/interruption.json results/interruption-before-resume-1.json
fi
cat /run/systemd/shutdown/scheduled > results/resume-1-shutdown-timer.txt
finish() {
    status=$?
    trap - EXIT
    printf '%s\n' "$status" > results/resume-1-exit-code.txt
    aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors || true
    exit "$status"
}
trap finish EXIT
aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors
timeout --signal=TERM --kill-after=120 "$remaining_seconds" python -u -B rl_elite_batched/train.py --output results --groups 25 --group-size 8 --eval-repeats 20 --wall-hours 6.5 >> results/train.log 2>&1
python -B rl_elite_batched/report.py results > results/report.log 2>&1
aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors
