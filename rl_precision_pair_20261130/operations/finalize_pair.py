"""Retrieve both sequential arms and clean up their one shared task instance."""
from datetime import datetime, timezone
import json
import subprocess
import time
from deploy import ROOT, PREFIX, ENV, HELPER, aws, save

OP = ROOT / 'operations'
run = json.loads((OP / 'fp32/aws-run.json').read_text())
iid = run['instance_id']


def optional(uri, path):
    result = subprocess.run(['aws', 's3', 'cp', uri, str(path), '--only-show-errors'],
        env=ENV, capture_output=True, text=True, timeout=60)
    if result.returncode:
        if any(s in result.stderr for s in ('404', 'does not exist', 'NoSuchKey')):
            return None
        raise RuntimeError(result.stderr)
    return json.loads(path.read_text())


def finish():
    row = json.loads(aws('ec2', 'describe-instances', '--instance-ids', iid,
                         '--query', 'Reservations[0].Instances[0]'))
    tags = {t['Key']: t['Value'] for t in row['Tags']}
    assert tags['owner'] == 'claude' and tags['Name'] == run['name']
    queue = optional(PREFIX + '/queue-status.json', OP / 'queue-status.json')
    if row['State']['Name'] == 'running' and (not queue or queue['phase'] not in ('finished', 'handoff_failed')):
        return False
    if row['State']['Name'] == 'running' and queue['phase'] == 'handoff_failed' and not queue.get('fp16_claimed'):
        status = json.loads(aws('ssm', 'get-command-invocation', '--instance-id', iid,
            '--command-id', run['command_id'], '--query', 'Status'))
        if status in ('Pending', 'InProgress', 'Delayed'):
            return False
    reports = {}
    for precision in ('fp32', 'fp16'):
        folder = OP / precision
        folder.mkdir(exist_ok=True)
        summary = optional(PREFIX + '/' + precision + '/results/evaluation-summary.json', folder / 'evaluation-summary.json')
        receipt = optional(PREFIX + '/' + precision + '/artifacts/snapshot-receipt.json', folder / 'snapshot-receipt.json')
        failure = optional(PREFIX + '/' + precision + '/results/interruption.json', folder / 'interruption.json')
        reports[precision] = dict(complete=bool(summary and summary['target_updates']==200
            and len(summary['outputs'])==50 and receipt and receipt.get('full_s3_readback_verified')),
            receipt=receipt, failure=failure)
    save(OP / 'terminal-pair.json', dict(queue=queue, branches=reports))
    if row['State']['Name'] not in ('shutting-down', 'terminated'):
        subprocess.run([HELPER, 'down', iid], env=ENV, check=True, timeout=60)
    for attempt in range(90):
        state = json.loads(aws('ec2', 'describe-instances', '--instance-ids', iid,
            '--query', 'Reservations[0].Instances[0].State.Name'))
        if state == 'terminated':
            break
        if attempt == 36 and all(v['receipt'] and v['receipt'].get('full_s3_readback_verified') for v in reports.values()):
            aws('ec2', 'terminate-instances', '--instance-ids', iid, '--force', '--skip-os-shutdown')
            save(OP / 'forced-cleanup.json', dict(instance_id=iid, reason='Both archives verified; termination stalled for three minutes'))
        time.sleep(5)
    assert state == 'terminated', state
    for _ in range(30):
        volume = subprocess.run(['aws', 'ec2', 'describe-volumes', '--volume-ids', run['root_volume_id']],
            env=ENV, text=True, capture_output=True, timeout=60)
        if volume.returncode and 'InvalidVolume.NotFound' in volume.stderr:
            break
        time.sleep(5)
    assert volume.returncode and 'InvalidVolume.NotFound' in volume.stderr
    cleanup = dict(instance_id=iid, state='terminated', root_volume_deleted=True,
                   verified_at=datetime.now(timezone.utc).isoformat())
    save(OP / 'cleanup.json', cleanup)
    for precision in ('fp32', 'fp16'):
        path = OP / precision / 'aws-run.json'
        branch = json.loads(path.read_text())
        branch.update(status='complete' if reports[precision]['complete'] else 'interrupted_and_cleaned', cleanup=cleanup)
        save(path, branch)
        aws('s3', 'cp', str(path), PREFIX + '/' + precision + '/local-artifacts/aws-run.json', '--only-show-errors')
    optional(PREFIX + '/analysis/results.json', ROOT / 'analysis/results.json')
    from analyze_numerics import main as numerics
    numerics()
    save(OP / 'finalization.json', dict(cleanup=cleanup, branches=reports))
    aws('s3', 'cp', str(OP / 'finalization.json'), PREFIX + '/operations/finalization.json', '--only-show-errors')
    print(json.dumps(dict(status='finalized', branches={k:v['complete'] for k,v in reports.items()})), flush=True)
    return True


deadline = datetime.fromisoformat(run['launch_time']).timestamp() + 85*3600
while time.time() < deadline:
    try:
        if finish():
            break
    except Exception as exc:
        save(OP / 'pair-attention.json', dict(type=type(exc).__name__, error=str(exc), time=time.time()))
    time.sleep(45)
else:
    save(OP / 'pair-attention.json', dict(error='Finalizer deadline reached; verify remote state', time=time.time()))
