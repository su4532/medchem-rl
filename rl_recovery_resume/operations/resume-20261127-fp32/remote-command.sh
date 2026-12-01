set -euo pipefail
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1
mkdir -p /opt/medchem-rl-resume
cd /opt/medchem-rl-resume
aws s3 cp s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-rl-resume-20261127-v3/resumptions/20261127-fp32/operations.tar.gz operations.tar.gz --only-show-errors
python3 -c 'import hashlib; assert hashlib.sha256(open("operations.tar.gz","rb").read()).hexdigest()=="8f406cc9351df4450eb3540f17a078c9b49773345b090e9ba197687871e5ddc5"'
tar -xzf operations.tar.gz
python3 -c 'import hashlib,json,pathlib; m=json.loads(pathlib.Path("operations/resume-20261127-fp32/operational-checksums.json").read_text()); assert all(hashlib.sha256(pathlib.Path(k).read_bytes()).hexdigest()==v for k,v in m.items())'
bash operations/resume-20261127-fp32/run.sh s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-rl-resume-20261127-v3 > restart-setup.log 2>&1
