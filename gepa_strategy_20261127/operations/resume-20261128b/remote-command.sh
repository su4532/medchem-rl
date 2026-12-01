set -euo pipefail
mkdir -p /opt/medchem-gepa-strategy
cd /opt/medchem-gepa-strategy
aws s3 cp s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-gepa-strategy-20261127-v2/resumptions/20261128b/operations.tar.gz operations.tar.gz --only-show-errors
python3 -c 'import hashlib; assert hashlib.sha256(open("operations.tar.gz","rb").read()).hexdigest()=='"'"'4d0ee5a30835bb16158b4b559418e74d417eadace7ef8f9bf018ed24f67ff6a4'"'"''
tar -xzf operations.tar.gz
if bash operations/resume-20261128b/run.sh s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-gepa-strategy-20261127-v2 > resume-setup.log 2>&1; then tail -5 resume-setup.log; else code=$?; aws s3 cp resume-setup.log s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-gepa-strategy-20261127-v2/resumptions/20261128b/setup-failure.log --only-show-errors || true; tail -80 resume-setup.log; exit "$code"; fi
