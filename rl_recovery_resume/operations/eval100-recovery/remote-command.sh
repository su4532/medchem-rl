set -euo pipefail
mkdir -p /opt/medchem-rl-eval100
cd /opt/medchem-rl-eval100
aws s3 cp s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-rl-resume-20261127-v3/eval100-recovery-20261128/code/bundle.tar.gz bundle.tar.gz --only-show-errors
python3 -c 'import hashlib; assert hashlib.sha256(open("bundle.tar.gz","rb").read()).hexdigest()=='"'"'f3ef6908206233c6f405f1df3db8a3eaf1f05fa3d6a555aeacc5b272ef5364dd'"'"''
tar -xzf bundle.tar.gz
if bash operations/eval100-recovery/run.sh s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-rl-resume-20261127-v3/eval100-recovery-20261128 > setup.log 2>&1; then tail -5 setup.log; else code=$?; aws s3 cp setup.log s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-rl-resume-20261127-v3/eval100-recovery-20261128/setup-failure.log --only-show-errors || true; tail -60 setup.log; exit "$code"; fi
