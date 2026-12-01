set -euo pipefail
mkdir -p /opt/medchem-rl-resume
cd /opt/medchem-rl-resume
aws s3 cp s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-rl-resume-20261127-v3/resumptions/20261128/operations.tar.gz operations.tar.gz --only-show-errors
python3 -c 'import hashlib; assert hashlib.sha256(open("operations.tar.gz","rb").read()).hexdigest()=='"'"'083e15db2dfd13492296bb1c8581c2665130e14430b68a299e0498561e9a0317'"'"''
tar -xzf operations.tar.gz
bash operations/resume-20261128/run.sh s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-rl-resume-20261127-v3 > resume-setup.log 2>&1
