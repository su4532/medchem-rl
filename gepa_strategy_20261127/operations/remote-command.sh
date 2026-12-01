set -euo pipefail
mkdir -p /opt/medchem-gepa-strategy
cd /opt/medchem-gepa-strategy
aws s3 cp s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-gepa-strategy-20261127-v2/bundle.tar.gz bundle.tar.gz --only-show-errors
python3 -c 'import hashlib; assert hashlib.sha256(open("bundle.tar.gz","rb").read()).hexdigest()=='"'"'ba2bc26ffe78faba38d67a170587badb4a4d04d502a4acf600aab6677098e4f0'"'"''
tar -xzf bundle.tar.gz
bash run_aws.sh s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-gepa-strategy-20261127-v2 > setup.log 2>&1
