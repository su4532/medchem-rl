"""One-run durable output and explicit cleanup; no recurring automation."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
ENV=dict(os.environ,AWS_REGION='us-east-1',AWS_DEFAULT_REGION='us-east-1',AWS_PAGER='')

def save(name,value):
    (ROOT/'operations'/name).write_text(json.dumps(value,indent=2)+'\n')

def aws(*args,check=True):
    p=subprocess.run(['aws',*args],env=ENV,text=True,capture_output=True,timeout=180)
    if check and p.returncode: raise RuntimeError(p.stderr.strip())
    return p

def main():
    run=json.loads((ROOT/'aws-run.json').read_text())
    iid=run['instance_id'];prefix=run['s3_prefix']
    deadline=datetime.datetime.fromisoformat(run['shutdown_timer']['shutdown_utc']).timestamp()+3600
    while time.time()<deadline:
        try:
            status=json.loads(aws('ssm','get-command-invocation','--instance-id',iid,
                '--command-id',run['command_id'],'--query','{status:Status,code:ResponseCode}','--output','json').stdout)
            if status['status'] not in ('Pending','InProgress','Delayed'): break
        except Exception as exc:
            save('attention.json',dict(error=str(exc),time=time.time()))
        time.sleep(30)
    else:
        status=dict(status='monitor_deadline',code=None)
    # The remote EXIT trap copies all evidence and verifies a full archive readback.
    receipt_path=ROOT/'operations/snapshot-receipt.json'
    got=aws('s3','cp',prefix+'/artifacts/snapshot-receipt.json',str(receipt_path),'--only-show-errors',check=False)
    receipt=json.loads(receipt_path.read_text()) if got.returncode==0 else None
    save('terminal.json',dict(worker=status,archive=receipt))
    instance=json.loads(aws('ec2','describe-instances','--instance-ids',iid,
        '--query','Reservations[0].Instances[0]','--output','json').stdout)
    tags={x['Key']:x['Value'] for x in instance.get('Tags',[])}
    assert tags.get('owner')=='claude' and tags.get('Name')==run['name']
    if instance['State']['Name']!='terminated':
        subprocess.run(['/Users/linair23/Desktop/projects/compute/aws/bin/gpu-ec2','down',iid],env=ENV,check=True)
    for _ in range(90):
        state=json.loads(aws('ec2','describe-instances','--instance-ids',iid,
            '--query','Reservations[0].Instances[0].State.Name','--output','json').stdout)
        if state=='terminated': break
        time.sleep(10)
    assert state=='terminated'
    volume=aws('ec2','describe-volumes','--volume-ids',run['root_volume_id'],check=False)
    assert volume.returncode and 'InvalidVolume.NotFound' in volume.stderr
    cleanup=dict(instance_id=iid,state=state,root_volume_deleted=True,verified_at=time.time())
    save('cleanup.json',cleanup)
    run.update(status='compute_complete' if status['status']=='Success' else 'interrupted_and_cleaned',cleanup=cleanup)
    (ROOT/'aws-run.json').write_text(json.dumps(run,indent=2)+'\n')
    for name in ['evaluations','gepa-run','reviewer-calls','audit','operations','requests']:
        if (ROOT/name).exists():aws('s3','sync',str(ROOT/name),prefix+'/local-artifacts/'+name+'/','--only-show-errors')
    for name in ['complete.json','gepa-best.json','controller.log','controller-interruption.json','evaluation-events.jsonl','aws-run.json']:
        if (ROOT/name).exists():aws('s3','cp',str(ROOT/name),prefix+'/local-artifacts/'+name,'--only-show-errors')
    save('finalization.json',dict(status='finished',cleanup=cleanup,archive_verified=bool(receipt and receipt.get('full_s3_readback_verified'))))

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        save('finalization-error.json',dict(error=str(exc),time=time.time()))
        raise
