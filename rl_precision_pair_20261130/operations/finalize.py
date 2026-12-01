"""Retrieve terminal results and verify cleanup; remote work does not rely on this."""
from datetime import datetime, timezone
import json
import subprocess
import sys
import time
from deploy import ROOT, ENV, HELPER, aws, save

precision = sys.argv[1]
assert precision in ('fp16', 'fp32')
OP = ROOT / 'operations' / precision
run = json.loads((OP / 'aws-run.json').read_text())
iid = run['instance_id']; prefix = run['s3_prefix']


def optional(relative, destination):
    result = subprocess.run(['aws', 's3', 'cp', prefix + '/' + relative, str(destination), '--only-show-errors'],
                            env=ENV, capture_output=True, text=True, timeout=60)
    if result.returncode:
        if '404' in result.stderr or 'does not exist' in result.stderr or 'NoSuchKey' in result.stderr:
            return None
        raise RuntimeError(result.stderr)
    return json.loads(destination.read_text())


def finish():
    row = json.loads(aws('ec2', 'describe-instances', '--instance-ids', iid, '--query', 'Reservations[0].Instances[0]'))
    tags = {t['Key']: t['Value'] for t in row['Tags']}
    assert tags['owner'] == 'claude' and tags['Name'] == run['name']
    status = json.loads(aws('ssm', 'get-command-invocation', '--instance-id', iid,
        '--command-id', run['command_id'], '--query', '{status:Status,code:ResponseCode}'))
    if status['status'] in ('Pending', 'InProgress', 'Delayed') and row['State']['Name'] == 'running':
        return False
    receipt = optional('artifacts/snapshot-receipt.json', OP / 'snapshot-receipt.json')
    summary = optional('results/evaluation-summary.json', OP / 'evaluation-summary.json')
    failure = optional('results/interruption.json', OP / 'interruption.json')
    save(OP / 'terminal-worker.json', dict(command=status, receipt=receipt, failure=failure))
    if row['State']['Name'] not in ('shutting-down', 'terminated'):
        subprocess.run([HELPER, 'down', iid], env=ENV, check=True, timeout=60)
    # Each call is short; avoid a blocking AWS waiter with a mismatched subprocess timeout.
    for attempt in range(90):
        state = json.loads(aws('ec2', 'describe-instances', '--instance-ids', iid,
                              '--query', 'Reservations[0].Instances[0].State.Name'))
        if state == 'terminated':
            break
        if attempt == 36 and receipt and receipt.get('full_s3_readback_verified'):
            aws('ec2', 'terminate-instances', '--instance-ids', iid, '--force', '--skip-os-shutdown')
            save(OP / 'forced-cleanup.json', dict(instance_id=iid, reason='Verified archive; termination stalled for three minutes'))
        time.sleep(5)
    assert state == 'terminated', state
    for _ in range(30):
        volume = subprocess.run(['aws', 'ec2', 'describe-volumes', '--volume-ids', run['root_volume_id']],
                                env=ENV, capture_output=True, text=True, timeout=60)
        if volume.returncode and 'InvalidVolume.NotFound' in volume.stderr:
            break
        time.sleep(5)
    assert volume.returncode and 'InvalidVolume.NotFound' in volume.stderr
    complete = bool(summary and receipt and receipt.get('full_s3_readback_verified')
                    and summary['target_updates'] == 200 and len(summary['outputs']) == 50)
    save(OP / 'cleanup.json', dict(instance_id=iid, state='terminated', root_volume_deleted=True,
         verified_at=datetime.now(timezone.utc).isoformat()))
    run['status'] = 'complete' if complete else 'interrupted_and_cleaned'
    save(OP / 'aws-run.json', run)
    for name in ('aws-run.json', 'cleanup.json', 'terminal-worker.json'):
        aws('s3', 'cp', str(OP / name), prefix + '/local-artifacts/' + name, '--only-show-errors')
    pair_result = subprocess.run(['aws', 's3', 'cp', run['pair_s3_prefix'] + '/analysis/results.json',
        str(ROOT / 'analysis/results.json'), '--only-show-errors'], env=ENV, capture_output=True, text=True, timeout=60)
    print(json.dumps(dict(precision=precision, status=run['status'], paired_analysis_downloaded=pair_result.returncode == 0)), flush=True)
    return True


deadline = datetime.fromisoformat(run['shutdown_timer']['shutdown_utc']).timestamp() + 24 * 3600
while time.time() < deadline:
    try:
        if finish():
            break
    except Exception as exc:
        save(OP / 'attention.json', dict(type=type(exc).__name__, message=str(exc), time=time.time()))
    time.sleep(45)
else:
    save(OP / 'attention.json', dict(error='Local finalizer deadline reached; verify bounded remote termination', time=time.time()))
