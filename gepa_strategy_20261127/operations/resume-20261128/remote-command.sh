set -euo pipefail
mkdir -p /opt/medchem-gepa-strategy
cd /opt/medchem-gepa-strategy
aws s3 cp s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-gepa-strategy-20261127-v2/resumptions/20261128/operations.tar.gz operations.tar.gz --only-show-errors
python3 -c 'import hashlib; assert hashlib.sha256(open("operations.tar.gz","rb").read()).hexdigest()=='"'"'4ca3361ab30c991e12c2d2449cc931d97d7a704d4f8a4c38ac68d7f7c95d8bfc'"'"''
tar -xzf operations.tar.gz
bash operations/resume-20261128/run.sh s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-gepa-strategy-20261127-v2 > resume-setup.log 2>&1
