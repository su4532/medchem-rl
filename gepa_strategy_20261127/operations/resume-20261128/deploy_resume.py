"""Resume either preserved experiment without modifying its scientific sources."""
import datetime
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ENV=dict(os.environ,AWS_REGION='us-east-1',AWS_DEFAULT_REGION='us-east-1',AWS_PAGER='')
HELPER='/Users/linair23/Desktop/projects/compute/aws/bin/gpu-ec2'

def aws(*args):
    for attempt in range(20):
        p=subprocess.run(['aws',*args],env=ENV,text=True,capture_output=True,timeout=180)
        if p.returncode==0:return p.stdout
        if not any(s in p.stderr.lower() for s in ['oauth2token','aws_io_','expired','connection','invocationdoesnotexist']):raise RuntimeError(p.stderr)
        time.sleep(min(30,3*(attempt+1)))
    raise RuntimeError(p.stderr)

def short_command(iid,command):
    cid=aws('ssm','send-command','--instance-ids',iid,'--document-name','AWS-RunShellScript',
        '--parameters',json.dumps(dict(commands=[command],executionTimeout=['120'])),'--query','Command.CommandId','--output','text').strip()
    while True:
        r=json.loads(aws('ssm','get-command-invocation','--instance-id',iid,'--command-id',cid,'--output','json'))
        if r['Status'] not in ['Pending','InProgress','Delayed']:return r
        time.sleep(3)

def main():
    root=Path(sys.argv[1]).resolve();iid=sys.argv[2]
    op=root/'operations'/sys.argv[3]
    version=op.name.removeprefix('resume-')
    rl=root.name=='rl_recovery_resume';hours=24 if rl else 6
    old=json.loads((op/'previous-aws-run.json').read_text());prefix=old['s3_prefix']
    row=json.loads(aws('ec2','describe-instances','--instance-ids',iid,'--query','Reservations[0].Instances[0]','--output','json'))
    tags={x['Key']:x['Value'] for x in row['Tags']}
    expected='medchem-fp32-resume-20261128' if rl else 'medchem-gepa-resume-20261128'
    assert tags['owner']=='claude' and tags['Name']==expected and row['State']['Name']=='running'
    probe=short_command(iid,'nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader; cat /run/systemd/shutdown/scheduled')
    (op/'preflight.json').write_text(json.dumps(probe,indent=2)+'\n')
    if 'USEC=' not in probe['StandardOutputContent']:
        short_command(iid,f'shutdown -h +{hours*60}')
    timer=short_command(iid,'cat /run/systemd/shutdown/scheduled')
    fields=dict(x.split('=',1) for x in timer['StandardOutputContent'].splitlines())
    assert fields['MODE']=='poweroff' and 3600<int(fields['USEC'])/1e6-time.time()<hours*3600+60
    run={k:v for k,v in old.items() if k not in ['cleanup','command_id','controller_pid','finalizer_pid','monitor_command_id','ready_last_modified']}
    run.update(instance_id=iid,root_volume_id=row['BlockDeviceMappings'][0]['Ebs']['VolumeId'],
        name=expected,launch_time=row['LaunchTime'],instance_type=row['InstanceType'],availability_zone=row['Placement']['AvailabilityZone'],
        spot=row.get('InstanceLifecycle')=='spot',spot_request_id=row.get('SpotInstanceRequestId'),hours=hours,status='resuming',
        shutdown_timer=dict(verified=True,usec=int(fields['USEC']),shutdown_utc=datetime.datetime.fromtimestamp(int(fields['USEC'])/1e6,datetime.timezone.utc).isoformat()),
        operational_restart='operations/'+op.name,price_quote_usd_per_hour=(2.5078 if row.get('InstanceLifecycle')=='spot' else {'g7e.2xlarge':3.36312,'g7e.4xlarge':3.99816}[row['InstanceType']]) if rl else 2.24208)
    if rl:run.update(restart_from_shaped_updates=20,restart_from_completed_groups=47,remaining_shaped_updates=80)
    (root/'aws-run.json').write_text(json.dumps(run,indent=2)+'\n')
    remote='/opt/medchem-rl-resume' if rl else '/opt/medchem-gepa-strategy'
    sha=(op/'bundle-sha256.txt').read_text().strip()
    script='\n'.join(['set -euo pipefail',f'mkdir -p {remote}',f'cd {remote}',
        f'aws s3 cp {shlex.quote(prefix+"/resumptions/"+version+"/operations.tar.gz")} operations.tar.gz --only-show-errors',
        'python3 -c '+shlex.quote('import hashlib; assert hashlib.sha256(open("operations.tar.gz","rb").read()).hexdigest()=='+repr(sha)),
        'tar -xzf operations.tar.gz',
        f'if bash operations/{op.name}/run.sh {shlex.quote(prefix)} > resume-setup.log 2>&1; then tail -5 resume-setup.log; else code=$?; aws s3 cp resume-setup.log {shlex.quote(prefix+"/resumptions/"+version+"/setup-failure.log")} --only-show-errors || true; tail -80 resume-setup.log; exit "$code"; fi'])
    (op/'remote-command.sh').write_text(script+'\n')
    run['command_id']=aws('ssm','send-command','--instance-ids',iid,'--document-name','AWS-RunShellScript',
        '--parameters',json.dumps(dict(commands=['bash -lc '+shlex.quote(script)],executionTimeout=[str(hours*3600+1800)])),
        '--cloud-watch-output-config','CloudWatchOutputEnabled=true,CloudWatchLogGroupName=/claude/ec2',
        '--query','Command.CommandId','--output','text').strip()
    (root/'aws-run.json').write_text(json.dumps(run,indent=2)+'\n')
    py=root.parent/'pilot/.venv/bin/python'
    with (op/'finalizer.log').open('ab') as f:
        p=subprocess.Popen(['/usr/bin/caffeinate','-i',str(py),str(op/'finalizer_resilient.py')],cwd=root,env=ENV,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    run['finalizer_pid']=p.pid
    state='elite-gepa-recovery-20261126' if rl else 'gepa-strategy-20261127'
    args=['/usr/bin/caffeinate','-i',str(py),str(root.parent/'harness/isolated_codex.py'),
        '--state-dir',str(root.parent/'.benchmark-codex-state'/state),'--exclude-instructions','--',str(py),str(op/'controller_resilient.py')]
    with (root/'controller.log').open('ab') as f:
        f.write(b'\nRESUME_20261128_AUTH_RECOVERY\n')
        p=subprocess.Popen(args,cwd=root,env=ENV,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    run.update(controller_pid=p.pid,controller_command=args)
    (root/'aws-run.json').write_text(json.dumps(run,indent=2)+'\n')
    print(json.dumps({k:run[k] for k in ['instance_id','command_id','controller_pid','finalizer_pid','shutdown_timer']}),flush=True)

if __name__=='__main__':main()
