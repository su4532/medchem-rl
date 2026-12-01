"""Bounded one-run allocator for the already-authorized 80-update continuation."""
import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
OP=Path(__file__).resolve().parent
ENV=dict(os.environ,AWS_REGION='us-east-1',AWS_DEFAULT_REGION='us-east-1',AWS_PAGER='')
HELPER='/Users/linair23/Desktop/projects/compute/aws/bin/gpu-ec2'
NAME='medchem-fp32-resume-20261128'
DEPLOY=ROOT.parent/'gepa_strategy_20261127/operations/resume-20261128/deploy_resume.py'
SUBNETS=['subnet-0fff77aa25a54fa06','subnet-032db7a2f06a87dd8','subnet-0041b310cf1ac5213']

def save(**state):
    state['time']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    (OP/'capacity-state.json').write_text(json.dumps(state,indent=2)+'\n')
    print(json.dumps(state),flush=True)

def aws(*args):
    p=subprocess.run(['aws',*args],env=ENV,text=True,capture_output=True,timeout=180)
    if p.returncode:raise RuntimeError(p.stderr)
    return p.stdout

def main():
    deadline=time.monotonic()+3600
    for attempt in range(18):
        if time.monotonic()>deadline:break
        if (ROOT/'complete.json').exists():save(status='already_complete');return
        try:
            existing=json.loads(aws('ec2','describe-instances','--filters',
                'Name=tag:Name,Values='+NAME,'Name=instance-state-name,Values=pending,running',
                '--query','Reservations[].Instances[].InstanceId','--output','json'))
        except Exception as exc:
            save(status='waiting_for_aws_access',error=str(exc))
            time.sleep(45);continue
        if existing:
            save(status='existing_instance_requires_inspection',instances=existing);return
        # Alternate Spot and on-demand; one request at a time, all with the
        # original 96-GB GPU size and a bounded 24-hour worker lifetime.
        spot=attempt%2==0;subnet=SUBNETS[(attempt//2)%3]
        log=OP/f'capacity-attempt-{attempt:02d}.log'
        args=[HELPER,'up','--type','g7e.2xlarge','--hours','24','--disk-gb','100',
              '--subnet-id',subnet,'--name',NAME]+(['--spot'] if spot else [])
        save(status='requesting_capacity',attempt=attempt,spot=spot,subnet=subnet)
        with log.open('w') as f:
            process=subprocess.Popen(args,env=ENV,stdout=f,stderr=subprocess.STDOUT)
            recorded=None
            while process.poll() is None:
                match=re.search(r'^i-[0-9a-f]+$',log.read_text(),re.M)
                if match and recorded is None:
                    recorded=match.group();save(status='allocated_waiting_for_ssm',instance_id=recorded,attempt=attempt)
                time.sleep(5)
        text=log.read_text();match=re.search(r'^i-[0-9a-f]+$',text,re.M)
        if match:
            iid=match.group()
            if process.returncode:
                save(status='allocated_but_ssm_unready',instance_id=iid,attempt=attempt)
                # No scientific work was submitted. Explicitly release this
                # allocation; do not create a duplicate after a lost reply.
                subprocess.run([HELPER,'down',iid],env=ENV,check=True)
                return
            save(status='restoring_checkpoint',instance_id=iid,attempt=attempt)
            with (OP/'deploy.log').open('a') as f:
                p=subprocess.run([sys.executable,str(DEPLOY),str(ROOT),iid,OP.name],env=ENV,stdout=f,stderr=subprocess.STDOUT)
            save(status='submitted' if p.returncode==0 else 'deployment_needs_inspection',instance_id=iid,attempt=attempt)
            return
        if not any(s in text for s in ['InsufficientInstanceCapacity','MaxSpotInstanceCountExceeded','VcpuLimitExceeded','CreateOAuth2Token','AWS_IO_']):
            save(status='unexpected_launch_error',log=str(log));return
        save(status='waiting_for_capacity',attempt=attempt,last_error=text[-1200:])
        # A few minutes allow EC2 quota accounting and capacity to settle.
        for _ in range(4):
            if time.monotonic()>deadline:break
            time.sleep(45)
    save(status='capacity_unavailable_after_bounded_hour',checkpoint_updates=20)

if __name__=='__main__':main()
