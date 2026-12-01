set -euo pipefail
mkdir -p /opt/medchem-rl-resume
cd /opt/medchem-rl-resume
aws s3 cp s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-rl-resume-20261127-v3/resumptions/20261128b/operations.tar.gz operations.tar.gz --only-show-errors
python3 -c 'import hashlib; assert hashlib.sha256(open("operations.tar.gz","rb").read()).hexdigest()=='"'"'b1e3e8636f4ed8838a2ed3a7b44d7a21dba887b5b6aa53db3f9ded2d0e96fd7c'"'"''
tar -xzf operations.tar.gz
if bash operations/resume-20261128b/run.sh s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-rl-resume-20261127-v3 > resume-setup.log 2>&1; then tail -5 resume-setup.log; else code=$?; aws s3 cp resume-setup.log s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-rl-resume-20261127-v3/resumptions/20261128b/setup-failure.log --only-show-errors || true; tail -80 resume-setup.log; exit "$code"; fi
