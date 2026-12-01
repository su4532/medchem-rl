#!/usr/bin/env bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1
export RUN_S3_PREFIX="$1"
export HF_HOME=/opt/dlami/nvme/medchem-precision-hf
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd /opt/medchem-precision-compare
mkdir -p results checkpoint
finish() {
    status=$?
    trap - EXIT
    printf '%s\n' "$status" > results/exit-code.txt
    aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors || true
    python3 archive.py "$RUN_S3_PREFIX" > archive.log 2>&1 || true
    aws s3 cp archive.log "$RUN_S3_PREFIX/archive.log" --only-show-errors || true
    shutdown -h +2
    exit "$status"
}
trap finish EXIT
cat /run/systemd/shutdown/scheduled > results/shutdown-timer.txt
nvidia-smi > results/nvidia-smi.txt
python3 - <<'PY'
import hashlib,json,time
from pathlib import Path
timer=dict(line.split('=',1) for line in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
assert timer['MODE']=='poweroff' and int(timer['USEC'])/1e6-time.time()>3600
for name,h in json.loads(Path('source-checksums.json').read_text()).items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
PY
python3 -m pip install --quiet uv==0.9.7 boto3==1.42.0
python3 -m uv python install 3.11
python3 -m uv venv --python 3.11 /opt/medchem-precision-venv
python3 -m uv pip install --python /opt/medchem-precision-venv/bin/python torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python3 -m uv pip install --python /opt/medchem-precision-venv/bin/python -r source/requirements.txt boto3==1.42.0
export PATH=/opt/medchem-precision-venv/bin:$PATH
aws s3 cp s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-elite-recovery-rl-gepa-20261126-v2/training/results/checkpoint/ checkpoint/ --recursive --only-show-errors
python - <<'PY'
import importlib.metadata,json,hashlib
from pathlib import Path
assert json.loads(Path('checkpoint/metadata.json').read_text())['adapter_sha256']=='b8195ef4b0ceb97391c7d027475ae6c370cfbeb94735aca5b4c33ae3710cc252'
Path('results/package-versions.json').write_text(json.dumps({d.metadata['Name']:d.version for d in importlib.metadata.distributions()},indent=2))
Path('results/checkpoint-files.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('checkpoint').rglob('*') if p.is_file()},indent=2))
PY
for precision in bf16 fp16 fp32; do
    extra=()
    if [ "$precision" != fp32 ]; then extra=(--fresh); fi
    set +e
    timeout --signal=TERM --kill-after=60 3000 python -u compare.py --precision "$precision" "${extra[@]}" > "results/$precision.log" 2>&1
    phase_status=$?
    set -e
    printf '%s\n' "$phase_status" > "results/$precision-exit-code.txt"
    aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors
done
python - <<'PY'
import json
from pathlib import Path
root=Path('results')
summary={}
for precision in ['bf16','fp16','fp32']:
    summary[precision]={'exit_code':int((root/f'{precision}-exit-code.txt').read_text())}
    for name in ['replay','update','config']:
        path=root/precision/f'{name}.json'
        if path.exists():summary[precision][name]=json.loads(path.read_text())
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
PY
