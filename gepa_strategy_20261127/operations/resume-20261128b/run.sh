#!/usr/bin/env bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1
cd /opt/medchem-gepa-strategy
aws s3 cp "$1/resumptions/20261128/previous-snapshot.tar.gz" previous-snapshot.tar.gz --only-show-errors
python3 -c 'import hashlib; assert hashlib.sha256(open("previous-snapshot.tar.gz","rb").read()).hexdigest()=="697c71ea020a091ec20422052f9dbd70cf3e4783b9c36489d8211f9f5863903b"'
tar -xzf previous-snapshot.tar.gz
python3 - <<'VERIFY'
import json,hashlib
from pathlib import Path
for name,info in json.loads(Path('SNAPSHOT_MANIFEST.json').read_text()).items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==info['sha256'],name
archive=Path('results/previous-attempt-20261128b');archive.mkdir(exist_ok=True)
for name in ['worker.log','driver-exit-code.txt','archive.log']:
    p=Path('results')/name
    if p.exists():p.rename(archive/name)
VERIFY
bash run_aws.sh "$1"
