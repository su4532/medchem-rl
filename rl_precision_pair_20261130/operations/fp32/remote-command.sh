set -euo pipefail
mkdir -p /opt/medchem-precision-pair
cd /opt/medchem-precision-pair
aws s3 cp s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-precision-pair-20261130-v1/code/bundle.tar.gz bundle.tar.gz --only-show-errors
python3 -c 'import hashlib; assert hashlib.sha256(open("bundle.tar.gz","rb").read()).hexdigest()=='"'"'4c94643b859cd1b3e93739c0cbacf83fc7be871f71992c9f739f53a7d4b7e009'"'"''
tar -xzf bundle.tar.gz
if bash run.sh s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-precision-pair-20261130-v1 fp32 > setup.log 2>&1; then tail -5 setup.log; else code=$?; aws s3 cp setup.log s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-precision-pair-20261130-v1/fp32/setup-failure.log --only-show-errors || true; tail -60 setup.log; exit "$code"; fi
