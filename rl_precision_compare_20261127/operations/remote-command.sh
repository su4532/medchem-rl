#!/bin/bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1
mkdir -p /opt/medchem-precision-compare
cd /opt/medchem-precision-compare
aws s3 cp s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-precision-compare-20261127-v1/bundle.tar.gz bundle.tar.gz --only-show-errors
python3 -c 'import hashlib; assert hashlib.sha256(open("bundle.tar.gz","rb").read()).hexdigest()=="db7ca687bfc859280be02b3d43246eff1c7cbad730076c1d721ba8f67a3aebff"'
tar -xzf bundle.tar.gz
bash run.sh s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-precision-compare-20261127-v1 > driver.log 2>&1
