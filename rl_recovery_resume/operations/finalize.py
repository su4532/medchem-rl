"""One-run completion handling: verify durable output, release EC2, then analyze."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
ENV=dict(os.environ,AWS_REGION='us-east-1',AWS_DEFAULT_REGION='us-east-1',AWS_PAGER='')

def save(name,value):
    p=ROOT/'operations'/name
    p.write_text(json.dumps(value,indent=2)+'\n')

def aws(*args,check=True):
    p=subprocess.run(['aws',*args],env=ENV,text=True,capture_output=True,timeout=180)
    if check and p.returncode:raise RuntimeError(p.stderr.strip())
    return p

def event(kind,**values):
    print(json.dumps(dict(event=kind,time=datetime.datetime.now(datetime.timezone.utc).isoformat(),**values)),flush=True)

def main():
    run=json.loads((ROOT/'aws-run.json').read_text())
    iid=run['instance_id'];command=run['command_id'];prefix=run['s3_prefix']
    deadline=datetime.datetime.fromisoformat(run['shutdown_timer']['shutdown_utc']).timestamp()+7200
    while time.time()<deadline:
        try:
            status=json.loads(aws('ssm','get-command-invocation','--instance-id',iid,'--command-id',command,
                '--query','{status:Status,code:ResponseCode}','--output','json').stdout)
            if status['status'] not in ('Pending','InProgress','Delayed'):break
        except Exception as exc:
            save('finalizer-attention.json',dict(error=str(exc),instance_id=iid,at=time.time()))
        time.sleep(30)
    else:raise TimeoutError('Finalizer deadline exceeded; inspect resource state')
    receipt_path=ROOT/'operations/snapshot-receipt.json'
    receipt_result=aws('s3','cp',prefix+'/artifacts/snapshot-receipt.json',str(receipt_path),'--only-show-errors',check=False)
    receipt=json.loads(receipt_path.read_text()) if receipt_result.returncode==0 else None
    save('terminal-worker.json',dict(**status,receipt=receipt))
    if status['status']=='Success':
        assert receipt and receipt['status']=='verified' and receipt['full_s3_readback_verified']
    # A finished or failed worker has no remaining GPU work. Both have already
    # synchronized checkpoints and attempted archival in the worker exit trap.
    instance=json.loads(aws('ec2','describe-instances','--instance-ids',iid,
        '--query','Reservations[0].Instances[0]','--output','json').stdout)
    tags={x['Key']:x['Value'] for x in instance.get('Tags',[])}
    assert tags.get('owner')=='claude' and tags.get('Name')==run['name']
    termination=subprocess.run(['/Users/linair23/Desktop/projects/compute/aws/bin/gpu-ec2','down',iid],
        env=ENV,text=True,capture_output=True,timeout=180)
    assert termination.returncode==0,termination.stderr
    for _ in range(120):
        state=json.loads(aws('ec2','describe-instances','--instance-ids',iid,
            '--query','Reservations[0].Instances[0].State.Name','--output','json').stdout)
        if state=='terminated':break
        time.sleep(10)
    assert state=='terminated',state
    for _ in range(30):
        volume=aws('ec2','describe-volumes','--volume-ids',run['root_volume_id'],check=False)
        if volume.returncode and 'InvalidVolume.NotFound' in volume.stderr:break
        time.sleep(10)
    assert volume.returncode and 'InvalidVolume.NotFound' in volume.stderr
    spot_request=run.get('spot_request_id')
    if spot_request:
        spot=aws('ec2','describe-spot-instance-requests','--spot-instance-request-ids',spot_request,'--output','json',check=False)
        if spot.returncode==0:
            rows=json.loads(spot.stdout)['SpotInstanceRequests']
            if rows and rows[0]['State'] in ('open','active'):
                aws('ec2','cancel-spot-instance-requests','--spot-instance-request-ids',spot_request)
            latest_spot=json.loads(aws('ec2','describe-spot-instance-requests','--spot-instance-request-ids',spot_request,'--output','json').stdout)
            assert latest_spot['SpotInstanceRequests'][0]['State'] in ('cancelled','closed','failed')
        else:assert 'InvalidSpotInstanceRequestID.NotFound' in spot.stderr
    cleanup=dict(instance_id=iid,state=state,root_volume_id=run['root_volume_id'],root_volume_deleted=True,spot_request_closed=bool(spot_request),
        verified_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save('cleanup.json',cleanup);event('cleanup_complete',**cleanup)
    latest=json.loads((ROOT/'aws-run.json').read_text());latest['cleanup']=cleanup
    latest['status']='compute_complete_analysis_pending' if status['status']=='Success' else 'failed_and_cleaned'
    (ROOT/'aws-run.json').write_text(json.dumps(latest,indent=2)+'\n')
    if status['status']!='Success':
        python=ROOT.parent/'pilot/.venv/bin/python'
        subprocess.run([str(python),str(ROOT/'analyze.py')],check=True)
        for folder in ('evaluations','gepa-run','reviewer-calls','audit','analysis'):
            if (ROOT/folder).exists():aws('s3','sync',str(ROOT/folder),prefix+'/local-artifacts/'+folder+'/','--only-show-errors')
        save('failure-summary.json',dict(status='failed_and_cleaned',worker=status,checkpoint_preserved=True,receipt=receipt))
        event('worker_failed',**status);return
    # The controller may need a few seconds to retrieve the final response.
    for _ in range(60):
        if (ROOT/'complete.json').exists():break
        time.sleep(5)
    assert (ROOT/'complete.json').exists(),'Controller result needs recovery; GPU output is durable'
    completion=json.loads((ROOT/'complete.json').read_text())
    assert completion['training']['additional_optimizer_updates']==100
    python=ROOT.parent/'pilot/.venv/bin/python'
    subprocess.run([str(python),str(ROOT/'analyze.py')],check=True)
    analysis=json.loads((ROOT/'analysis/results.json').read_text())
    expected={'matched-original-off':100,'matched-original-on':100,'shaped-contract-base':50,'shaped-contract-original-adapter':50,'gepa-base':50,'shaped-rl-020':50,'shaped-rl-050':50,'shaped-rl-100':50}
    assert {k:v['overall']['n'] for k,v in analysis['conditions'].items()}==expected
    assert analysis['independent_raw_label_graph_audit_episodes']==500
    latest=json.loads((ROOT/'aws-run.json').read_text());latest['status']='complete'
    (ROOT/'aws-run.json').write_text(json.dumps(latest,indent=2)+'\n')
    for folder in ('evaluations','gepa-run','reviewer-calls','audit','analysis'):
        aws('s3','sync',str(ROOT/folder),prefix+'/local-artifacts/'+folder+'/','--only-show-errors')
    for name in ('aws-run.json','complete.json','gepa-best.json','controller.log'):
        aws('s3','cp',str(ROOT/name),prefix+'/local-artifacts/'+name,'--only-show-errors')
    save('finalization.json',dict(status='complete',cleanup=cleanup,
        binary_and_shaped_results='analysis/results.json',snapshot=receipt))
    event('analysis_and_backup_complete')

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        save('finalization-error.json',dict(type=type(exc).__name__,error=str(exc),at=time.time()))
        raise
