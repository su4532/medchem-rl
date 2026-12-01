"""Retrieve, audit, and clean up this single evaluation-only recovery."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

OP = Path(__file__).resolve().parent
ROOT = OP.parents[1]
ENV = dict(os.environ, AWS_REGION='us-east-1', AWS_DEFAULT_REGION='us-east-1', AWS_PAGER='')
HELPER = '/Users/linair23/Desktop/projects/compute/aws/bin/gpu-ec2'


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def aws(*args, check=True):
    for attempt in range(12):
        result = subprocess.run(['aws', *args], env=ENV, text=True, capture_output=True, timeout=180)
        if not result.returncode or not any(s in result.stderr.lower() for s in (
                'expired', 'connection', 'oauth2token', 'aws_io_', 'invocationdoesnotexist')):
            break
        time.sleep(10)
    if check and result.returncode:
        raise RuntimeError(result.stderr)
    return result


def main():
    run = json.loads((OP / 'aws-run.json').read_text())
    iid = run['instance_id']; prefix = run['s3_prefix']
    deadline = datetime.fromisoformat(run['shutdown_timer']['shutdown_utc']).timestamp() + 3600
    while time.time() < deadline:
        status = json.loads(aws('ssm', 'get-command-invocation', '--instance-id', iid,
             '--command-id', run['command_id'], '--query', '{status:Status,code:ResponseCode}').stdout)
        if status['status'] not in ('Pending', 'InProgress', 'Delayed'):
            break
        time.sleep(15)
    else:
        raise TimeoutError('Recovery finalizer deadline exceeded')
    receipt_path = OP / 'snapshot-receipt.json'
    receipt_result = aws('s3', 'cp', prefix + '/artifacts/snapshot-receipt.json',
                        str(receipt_path), '--only-show-errors', check=False)
    receipt = json.loads(receipt_path.read_text()) if receipt_result.returncode == 0 else None
    save(OP / 'terminal-worker.json', dict(**status, receipt=receipt))
    if status['status'] == 'Success':
        assert receipt and receipt['status'] == 'verified' and receipt['full_s3_readback_verified']
        aws('s3', 'cp', prefix + '/results/updates-100/summary.json',
            str(OP / 'evaluation-100-remote.json'), '--only-show-errors')
    row = json.loads(aws('ec2', 'describe-instances', '--instance-ids', iid,
                     '--query', 'Reservations[0].Instances[0]').stdout)
    tags = {t['Key']: t['Value'] for t in row['Tags']}
    assert tags['owner'] == 'claude' and tags['Name'] == run['name']
    if row['State']['Name'] not in ('shutting-down', 'terminated'):
        subprocess.run([HELPER, 'down', iid], env=ENV, check=True)
    for _ in range(120):
        state = json.loads(aws('ec2', 'describe-instances', '--instance-ids', iid,
                               '--query', 'Reservations[0].Instances[0].State.Name').stdout)
        if state == 'terminated':
            break
        time.sleep(5)
    assert state == 'terminated', state
    for _ in range(30):
        volume = aws('ec2', 'describe-volumes', '--volume-ids', run['root_volume_id'], check=False)
        if volume.returncode and 'InvalidVolume.NotFound' in volume.stderr:
            break
        time.sleep(5)
    assert volume.returncode and 'InvalidVolume.NotFound' in volume.stderr
    if run.get('spot_request_id'):
        request_id = run['spot_request_id']
        spot = json.loads(aws('ec2', 'describe-spot-instance-requests',
                         '--spot-instance-request-ids', request_id).stdout)['SpotInstanceRequests'][0]
        if spot['State'] in ('open', 'active'):
            aws('ec2', 'cancel-spot-instance-requests', '--spot-instance-request-ids', request_id)
        spot = json.loads(aws('ec2', 'describe-spot-instance-requests',
                         '--spot-instance-request-ids', request_id).stdout)['SpotInstanceRequests'][0]
        assert spot['State'] in ('closed', 'cancelled', 'failed')
    cleanup = dict(instance_id=iid, state='terminated', root_volume_deleted=True,
                   spot_request_closed=bool(run.get('spot_request_id')),
                   verified_at=datetime.now(timezone.utc).isoformat())
    save(OP / 'cleanup.json', cleanup)
    run.update(status='compute_complete' if status['status'] == 'Success' else 'failed_and_cleaned',
               cleanup=cleanup)
    save(OP / 'aws-run.json', run)
    assert status['status'] == 'Success', status
    sys.path.insert(0, str(ROOT))
    import controller
    import analyze
    raw = json.loads((OP / 'evaluation-100-remote.json').read_text())
    assert raw['target_updates'] == 100 and len(raw['outputs']) == 50
    assert raw['training']['additional_optimizer_updates'] == 100
    request = json.loads((OP / 'request.json').read_text())
    assert [o['result']['item'] for o in raw['outputs']] == request['items']
    rows, data = analyze.load_panel()
    latest = [analyze.inspect(o, rows, data) for o in raw['outputs']]
    controller.save_evaluation('shaped-rl-100', 'shaped-100', 'shaped',
                               request['strategy'], raw['outputs'])
    analyze.main()
    conditions = {}
    pass8 = {}
    for label in ('shaped-contract-base', 'shaped-contract-original-adapter',
                  'shaped-rl-020', 'shaped-rl-050', 'shaped-rl-100'):
        outputs = json.loads((ROOT / 'evaluations' / (label + '.json')).read_text())['outputs']
        episodes = [analyze.inspect(o, rows, data) for o in outputs]
        assert [e['key'] for e in episodes] == [e['key'] for e in latest]
        conditions[label] = episodes
        target_hits = {}
        for target in sorted({e['target'] for e in episodes}):
            selected = [e for e, o in zip(episodes, outputs)
                        if e['target'] == target and o['result']['item']['sample'] < 8]
            assert len(selected) == 8
            target_hits[target] = int(any(e['success'] for e in selected))
        pass8[label] = dict(targets_recovered=sum(target_hits.values()), targets=5,
                            pass_at_8=sum(target_hits.values()) / 5,
                            per_target=target_hits, selection='fixed sample indices 0 through 7')
    report = dict(independent_label_graph_history_audit='PASS',
        conditions={k: analyze.summarize(v) for k, v in conditions.items()},
        comparisons={k: analyze.paired(v, latest) for k, v in conditions.items() if k != 'shaped-rl-100'},
        pass_at_8=pass8,
        interpretation='Matched seeds on five fixed targets and starts; not new-target generalization.',
        recovery=dict(completed_batches_reused=1, reused_episodes=8, new_episodes=42,
                      source_prefix=prefix, training_repeated=False))
    save(ROOT / 'analysis/evaluation-100.json', report)
    save(ROOT / 'training-summary-100.json', raw['training'])
    completion = dict(status='complete', training=raw['training'],
                      evaluation_recovery=str(OP.relative_to(ROOT)), cleanup=cleanup)
    save(ROOT / 'complete.json', completion)
    original = json.loads((ROOT / 'aws-run.json').read_text())
    original.update(status='complete_with_evaluation_recovery',
                    evaluation_recovery=dict(path=str(OP.relative_to(ROOT)), cleanup=cleanup))
    save(ROOT / 'aws-run.json', original)
    parent_prefix = run['parent_s3_prefix']
    for folder in ('evaluations', 'analysis'):
        aws('s3', 'sync', str(ROOT / folder), parent_prefix + '/local-artifacts/' + folder + '/', '--only-show-errors')
    for name in ('aws-run.json', 'complete.json', 'training-summary-100.json'):
        aws('s3', 'cp', str(ROOT / name), parent_prefix + '/local-artifacts/' + name, '--only-show-errors')
    run['status'] = 'complete'
    save(OP / 'aws-run.json', run)
    save(OP / 'finalization.json', dict(status='complete', cleanup=cleanup, receipt=receipt))
    for name in ('aws-run.json', 'cleanup.json', 'finalization.json'):
        aws('s3', 'cp', str(OP / name), prefix + '/local-artifacts/' + name, '--only-show-errors')
    print(json.dumps(dict(event='complete', hits=report['conditions']['shaped-rl-100']['hits'],
                          mean_gain=report['conditions']['shaped-rl-100']['mean_gain'])), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        save(OP / 'attention.json', dict(type=type(exc).__name__, error=str(exc), at=time.time()))
        raise
