#!/usr/bin/env bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1 RUN_S3_PREFIX="$1"
export HF_HOME=/opt/dlami/nvme/medchem-elite-hf
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH=/opt/medchem-elite-venv/bin:$PATH
cd /opt/medchem-elite-precision
finish() {
    status=$?
    trap - EXIT
    printf '%s\n' "$status" > results/precision-driver-exit-code.txt
    aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors || true
    exit "$status"
}
trap finish EXIT
cat /run/systemd/shutdown/scheduled > results/precision-shutdown-timer.txt
python -c 'import importlib.metadata; print("\n".join(sorted(d.metadata["Name"]+"=="+d.version for d in importlib.metadata.distributions())))' > results/precision-package-versions.txt
cmp results/package-versions.txt results/precision-package-versions.txt
sha256sum rl_elite_precision/*.py rl_elite_precision/requirements.txt rl_elite_precision/model.json rl_elite_precision/lineage.json rl_elite_precision/panel/manifest.json > results/executed-sources-v3.sha256
python -B rl_elite_precision/test_environment.py > results/environment-tests-v3.log 2>&1
python -B rl_elite_precision/test_gradients.py > results/gradient-tests-v3.log 2>&1
python -B rl_elite_precision/test_precision.py > results/precision-tests.log 2>&1
python -u -B rl_elite_precision/test_real_precision.py > results/precision-fit-probe.log 2>&1
aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors
remaining_seconds=$(python - <<'PY'
import time
from pathlib import Path
timer=dict(line.split('=',1) for line in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
remaining=int(int(timer['USEC'])/1e6-time.time()-600)
assert timer['MODE']=='poweroff' and remaining>600
print(remaining)
PY
)
timeout --signal=TERM --kill-after=120 "$remaining_seconds" python -u -B rl_elite_precision/train.py --output results --groups 25 --group-size 8 --eval-repeats 20 --wall-hours 6.5 >> results/train.log 2>&1
python -B rl_elite_precision/report.py results > results/report-v3.log 2>&1
aws s3 sync results/ "$RUN_S3_PREFIX/results/" --only-show-errors
