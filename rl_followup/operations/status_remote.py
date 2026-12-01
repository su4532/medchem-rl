"""Read-only experiment monitoring; publishes compact progress while the worker runs."""
import json
from pathlib import Path
import subprocess
import sys
import time
import boto3

root=Path('/opt/medchem-rl-followup');bucket,key=sys.argv[1].removeprefix('s3://').split('/',1)
s3=boto3.client('s3',region_name='us-east-1')
while True:
    try:
        metrics=[json.loads(p.read_text()) for p in sorted((root/'training/train').glob('group-*/metrics.json'))]
        committed=json.loads((root/'training/checkpoint/metadata.json').read_text())['completed_groups']
        metrics=[m for m in metrics if m['group']<committed]
        state=dict(time=time.time(),groups=len(metrics),updates=sum(x['optimizer_step'] for x in metrics),
            current_group=None if not metrics else metrics[-1]['group'],
            last_group=None if not metrics else {k:v for k,v in metrics[-1].items() if k!='likelihood_discrepancy'},
            rollout_turns=len(list((root/'results/jobs').rglob('turn-*.json'))),
            rollout_episodes=len(list((root/'results/jobs').rglob('result.json'))),
            finished_requests=len(list((root/'results/jobs').glob('*/answer.json'))),
            completed=(root/'training/complete.json').exists(),
            worker_exited=(root/'results/driver-exit-code-v2.txt').exists())
        gpu=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True,capture_output=True,timeout=10)
        state['gpu']=gpu.stdout.strip()
        s3.put_object(Bucket=bucket,Key=key+'/progress.json',Body=json.dumps(state).encode())
        if state['worker_exited']:break
    except Exception as exc:
        print(type(exc).__name__+': '+str(exc),flush=True)
    time.sleep(45)
