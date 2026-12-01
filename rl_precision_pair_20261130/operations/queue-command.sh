set -eu
mkdir -p /opt/medchem-precision-pair-queue
aws s3 cp s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-precision-pair-20261130-v1/operations/queue_fp16.py /opt/medchem-precision-pair-queue/queue_fp16.py --only-show-errors
python3 -c 'import hashlib; assert hashlib.sha256(open("/opt/medchem-precision-pair-queue/queue_fp16.py","rb").read()).hexdigest()=='"'"'17d1b693a025114dad1ceb11d1e41a5c1a8f90bf99dc95fc67c00cd4e19d29ba'"'"''
systemd-run --unit=medchem-fp16-after-fp32 --property=RuntimeMaxSec=216900 --setenv=AWS_REGION=us-east-1 --setenv=AWS_DEFAULT_REGION=us-east-1 /usr/bin/python3 -u /opt/medchem-precision-pair-queue/queue_fp16.py s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-precision-pair-20261130-v1 2157 4c94643b859cd1b3e93739c0cbacf83fc7be871f71992c9f739f53a7d4b7e009
systemctl is-active medchem-fp16-after-fp32.service
