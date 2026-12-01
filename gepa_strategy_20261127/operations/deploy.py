"""Deploy to the one explicitly recorded task instance, with verified cleanup timer."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
ENV=dict(os.environ,AWS_REGION='us-east-1',AWS_DEFAULT_REGION='us-east-1',AWS_PAGER='')
HELPER='/Users/linair23/Desktop/projects/compute/aws/bin/gpu-ec2'
PREFIX='s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-gepa-strategy-20261127-v2'

def aws(*args):
    return subprocess.check_output(['aws',*args],env=ENV,text=True,timeout=180)

def command(iid,script):
    cid=subprocess.check_output([HELPER,'run-bg',iid,script],env=ENV,text=True,timeout=180).strip()
    while True:
        try:
            result=json.loads(aws('ssm','get-command-invocation','--instance-id',iid,'--command-id',cid,'--output','json'))
        except subprocess.CalledProcessError:
            time.sleep(3)
            continue
        if result['Status'] not in ('Pending','InProgress','Delayed'):break
        time.sleep(3)
    return cid,result

def main():
    iid=sys.argv[1]
    row=json.loads(aws('ec2','describe-instances','--instance-ids',iid,'--query','Reservations[0].Instances[0]','--output','json'))
    tags={x['Key']:x['Value'] for x in row['Tags']}
    assert tags['owner']=='claude' and tags['Name']=='medchem-gepa-strategy-20261127'
    assert row['State']['Name']=='running'
    cid,probe=command(iid,'nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader; free -m; df -h / /opt/dlami/nvme; cat /run/systemd/shutdown/scheduled')
    (ROOT/'operations/preflight.json').write_text(json.dumps(probe,indent=2)+'\n')
    if 'USEC=' not in probe['StandardOutputContent']:
        subprocess.run([HELPER,'extend',iid,'8'],env=ENV,check=True)
        time.sleep(4)
    cid,timer=command(iid,'cat /run/systemd/shutdown/scheduled')
    assert timer['Status']=='Success'
    fields=dict(line.split('=',1) for line in timer['StandardOutputContent'].splitlines())
    remaining=int(fields['USEC'])/1e6-time.time()
    assert fields['MODE']=='poweroff' and 3600<remaining<=8*3600+60
    shutdown=datetime.datetime.fromtimestamp(int(fields['USEC'])/1e6,datetime.timezone.utc).isoformat()
    run=dict(instance_id=iid,root_volume_id=row['BlockDeviceMappings'][0]['Ebs']['VolumeId'],
        name=tags['Name'],instance_type=row['InstanceType'],availability_zone=row['Placement']['AvailabilityZone'],
        launch_time=row['LaunchTime'],s3_prefix=PREFIX,spot=False,hours=8,
        shutdown_timer=dict(verified=True,shutdown_utc=shutdown,usec=int(fields['USEC'])),
        status='setup',price_quote_usd_per_hour={'g6e.xlarge':1.861,'g6e.2xlarge':2.24208}[row['InstanceType']])
    (ROOT/'aws-run.json').write_text(json.dumps(run,indent=2)+'\n')
    sha=(ROOT/'bundle-sha256.txt').read_text().strip()
    script='\n'.join(['set -euo pipefail','mkdir -p /opt/medchem-gepa-strategy','cd /opt/medchem-gepa-strategy',
        f'aws s3 cp {shlex.quote(PREFIX+"/bundle.tar.gz")} bundle.tar.gz --only-show-errors',
        'python3 -c '+shlex.quote('import hashlib; assert hashlib.sha256(open("bundle.tar.gz","rb").read()).hexdigest()=='+repr(sha)),
        'tar -xzf bundle.tar.gz',f'bash run_aws.sh {shlex.quote(PREFIX)} > setup.log 2>&1'])
    (ROOT/'operations/remote-command.sh').write_text(script+'\n')
    cmd=subprocess.check_output([HELPER,'run-bg',iid,'bash -lc '+shlex.quote(script)],env=ENV,text=True,timeout=180).strip()
    run['command_id']=cmd
    (ROOT/'aws-run.json').write_text(json.dumps(run,indent=2)+'\n')
    with (ROOT/'operations/finalizer.log').open('ab') as f:
        proc=subprocess.Popen(['/usr/bin/caffeinate','-i',sys.executable,str(ROOT/'operations/finalize.py')],
            cwd=ROOT,env=ENV,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    run['finalizer_pid']=proc.pid
    py=ROOT.parent/'pilot/.venv/bin/python'
    args=['/usr/bin/caffeinate','-i',str(py),str(ROOT.parent/'harness/isolated_codex.py'),
        '--state-dir',str(ROOT.parent/'.benchmark-codex-state/gepa-strategy-20261127'),
        '--exclude-instructions','--',str(py),str(ROOT/'operations/controller_resilient.py')]
    with (ROOT/'controller.log').open('ab') as f:
        proc=subprocess.Popen(args,cwd=ROOT,env=ENV,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    run['controller_pid']=proc.pid;run['controller_command']=args
    (ROOT/'aws-run.json').write_text(json.dumps(run,indent=2)+'\n')
    print(json.dumps(run),flush=True)

if __name__=='__main__': main()
