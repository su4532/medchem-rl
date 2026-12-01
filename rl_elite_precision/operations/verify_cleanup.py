"""Wait for this task's instance and volume removal, then preserve receipts."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent.parent
env = dict(os.environ, AWS_REGION='us-east-1', AWS_DEFAULT_REGION='us-east-1', AWS_PAGER='')
state = json.loads((ROOT/'aws-run.json').read_text())
deadline = time.monotonic() + 600
while True:
    checks = []
    for args in [
        ['ec2', 'describe-instances', '--instance-ids', state['instance_id'], '--query',
         'Reservations[].Instances[].{id:InstanceId,state:State.Name,transition:StateTransitionReason}'],
        ['ec2', 'describe-volumes', '--volume-ids', state['root_volume_id'], '--query',
         'Volumes[].{id:VolumeId,state:State}']]:
        result = subprocess.run(['aws', *args, '--region', 'us-east-1', '--output', 'json'],
                                env=env, text=True, capture_output=True, timeout=90)
        checks.append(dict(args=args, code=result.returncode, stdout=result.stdout, stderr=result.stderr))
    terminated = checks[0]['code'] == 0 and json.loads(checks[0]['stdout'])[0]['state'] == 'terminated'
    removed = checks[1]['code'] != 0 and 'InvalidVolume.NotFound' in checks[1]['stderr']
    if terminated and removed:
        break
    print(json.dumps(dict(terminated=terminated, root_volume_deleted=removed)), flush=True)
    if time.monotonic() >= deadline:
        raise RuntimeError(json.dumps(checks))
    time.sleep(30)

now = datetime.datetime.now(datetime.timezone.utc)
cleanup = dict(**state['cleanup'], verified_at=now.isoformat(), instance_state='terminated',
               root_volume_deleted=True, proof=checks)
cleanup['compute_hours_upper_bound'] = (now-datetime.datetime.fromisoformat(state['instance_launch_time'])).total_seconds()/3600
cleanup['estimated_compute_usd_upper_bound'] = cleanup['compute_hours_upper_bound'] * state['compute_usd_hour']
cleanup['cost_note'] = 'Estimate from quoted instance rate; excludes storage and transfer and is not an AWS invoice.'
for directory in ['rl_elite', 'rl_elite_batched', 'rl_elite_precision']:
    path = ROOT.parent/directory/'aws-run.json'
    lifecycle = json.loads(path.read_text())
    lifecycle['cleanup'] = cleanup
    if directory == 'rl_elite_precision':
        lifecycle['status'] = 'complete_verified_gpu_terminated'
    path.write_text(json.dumps(lifecycle, indent=2)+'\n')
    subprocess.run(['aws', 's3', 'cp', str(path), lifecycle['s3_prefix']+'/operations/final-lifecycle.json',
                    '--only-show-errors'], env=env, check=True)
(ROOT/'operations/cleanup-verification.json').write_text(json.dumps(cleanup, indent=2)+'\n')
print(json.dumps(cleanup), flush=True)
