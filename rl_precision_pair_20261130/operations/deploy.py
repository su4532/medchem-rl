"""Launch one recorded, bounded branch; never implicitly replace an instance."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
HELPER = '/Users/linair23/Desktop/projects/compute/aws/bin/gpu-ec2'
PREFIX = 's3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-precision-pair-20261130-v1'
ENV = dict(os.environ, AWS_REGION='us-east-1', AWS_DEFAULT_REGION='us-east-1', AWS_PAGER='')


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj, indent=2) + '\n')
    temporary.replace(path)


def aws(*args):
    result = subprocess.run(['aws', *args], env=ENV, capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return result.stdout


def short(iid, command):
    cid = aws('ssm', 'send-command', '--instance-ids', iid, '--document-name', 'AWS-RunShellScript',
        '--parameters', json.dumps(dict(commands=[command], executionTimeout=['120'])),
        '--query', 'Command.CommandId', '--output', 'text').strip()
    for _ in range(40):
        try:
            result = json.loads(aws('ssm', 'get-command-invocation', '--instance-id', iid, '--command-id', cid))
        except RuntimeError as exc:
            if 'InvocationDoesNotExist' not in str(exc):
                raise
            time.sleep(3)
            continue
        if result['Status'] not in ('Pending', 'InProgress', 'Delayed'):
            assert result['Status'] == 'Success', result
            return result
        time.sleep(3)
    raise TimeoutError('Preflight did not finish')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('precision', choices=['fp16', 'fp32'])
    parser.add_argument('--subnet', default='subnet-0fff77aa25a54fa06')
    parser.add_argument('--instance-type', choices=['g7e.2xlarge', 'g7e.4xlarge'], default='g7e.2xlarge')
    args = parser.parse_args()
    op = ROOT / 'operations' / args.precision
    op.mkdir(exist_ok=True)
    path = op / 'aws-run.json'
    if path.exists():
        run = json.loads(path.read_text())
        assert 'command_id' not in run, 'Already dispatched; inspect existing command instead'
    else:
        name = 'medchem-pair-' + args.precision + '-20261130'
        existing = json.loads(aws('ec2', 'describe-instances', '--filters',
            'Name=tag:Name,Values=' + name, 'Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down',
            '--query', 'Reservations[].Instances[].InstanceId'))
        assert not existing, ('Unrecorded matching instance; inspect before launch', existing)
        run = dict(name=name, precision=args.precision, s3_prefix=PREFIX + '/' + args.precision,
                   pair_s3_prefix=PREFIX, instance_type=args.instance_type,
                   hours=24 if args.precision == 'fp16' else 36, status='launching')
        with (op / 'launch.log').open('a') as log:
            process = subprocess.Popen([HELPER, 'up', '--type', run['instance_type'],
                '--hours', str(run['hours']), '--disk-gb', '100', '--name', name,
                '--subnet-id', args.subnet], env=ENV, stdout=subprocess.PIPE, stderr=log, text=True)
            for line in process.stdout:
                log.write(line); log.flush()
                if re.fullmatch(r'i-[0-9a-f]+', line.strip()):
                    run['instance_id'] = line.strip()
                    save(path, run)
                    print(json.dumps(run), flush=True)
            assert process.wait() == 0, 'Launch/readiness failed; inspect launch.log and recorded instance'
        assert 'instance_id' in run
    iid = run['instance_id']
    row = json.loads(aws('ec2', 'describe-instances', '--instance-ids', iid, '--query', 'Reservations[0].Instances[0]'))
    tags = {t['Key']: t['Value'] for t in row['Tags']}
    assert tags['owner'] == 'claude' and tags['Name'] == run['name']
    assert row['State']['Name'] == 'running' and row['InstanceType'] == run['instance_type']
    run.update(root_volume_id=row['BlockDeviceMappings'][0]['Ebs']['VolumeId'],
               launch_time=row['LaunchTime'], availability_zone=row['Placement']['AvailabilityZone'])
    save(path, run)
    result = short(iid, 'nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader\nfree -m\ndf -h / /opt/dlami/nvme\nfor p in /AGENTS.md /opt/AGENTS.md; do if [ -f "$p" ]; then cat "$p"; fi; done')
    save(op / 'preflight.json', result)
    assert 'RTX PRO 6000' in result['StandardOutputContent']
    short(iid, 'test ! -f /AGENTS.md && test ! -f /opt/AGENTS.md')
    # The shared AMI can register with SSM without applying its boot timer.
    # Set the authorized bound if absent, then independently read it back.
    short(iid, 'if [ ! -f /run/systemd/shutdown/scheduled ]; then shutdown -h +' + str(run['hours'] * 60) + '; fi')
    timer = short(iid, 'cat /run/systemd/shutdown/scheduled')
    fields = dict(x.split('=', 1) for x in timer['StandardOutputContent'].splitlines())
    seconds = int(fields['USEC']) / 1e6 - time.time()
    assert fields['MODE'] == 'poweroff' and 7200 < seconds <= run['hours'] * 3600
    run['shutdown_timer'] = dict(usec=int(fields['USEC']),
        shutdown_utc=datetime.fromtimestamp(int(fields['USEC']) / 1e6, timezone.utc).isoformat())
    sha = (ROOT / 'operations/bundle-sha256.txt').read_text().strip()
    script = '\n'.join(['set -euo pipefail', 'mkdir -p /opt/medchem-precision-pair',
        'cd /opt/medchem-precision-pair',
        'aws s3 cp ' + shlex.quote(PREFIX + '/code/bundle.tar.gz') + ' bundle.tar.gz --only-show-errors',
        'python3 -c ' + shlex.quote('import hashlib; assert hashlib.sha256(open("bundle.tar.gz","rb").read()).hexdigest()==' + repr(sha)),
        'tar -xzf bundle.tar.gz',
        'if bash run.sh ' + shlex.quote(PREFIX) + ' ' + args.precision + ' > setup.log 2>&1; then tail -5 setup.log; else code=$?; aws s3 cp setup.log ' + shlex.quote(run['s3_prefix'] + '/setup-failure.log') + ' --only-show-errors || true; tail -60 setup.log; exit "$code"; fi'])
    (op / 'remote-command.sh').write_text(script + '\n')
    run['command_id'] = aws('ssm', 'send-command', '--instance-ids', iid,
        '--document-name', 'AWS-RunShellScript', '--parameters',
        json.dumps(dict(commands=['bash -lc ' + shlex.quote(script)], executionTimeout=['172800'])),
        '--cloud-watch-output-config', 'CloudWatchOutputEnabled=true,CloudWatchLogGroupName=/claude/ec2',
        '--query', 'Command.CommandId', '--output', 'text').strip()
    run['status'] = 'starting'
    save(path, run)
    with (op / 'finalizer.log').open('ab') as log:
        proc = subprocess.Popen(['/usr/bin/caffeinate', '-i', str(ROOT.parent / 'pilot/.venv/bin/python'),
            str(ROOT / 'operations/finalize.py'), args.precision], cwd=ROOT, env=ENV,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    run['finalizer_pid'] = proc.pid
    save(path, run)
    aws('s3', 'cp', str(path), run['s3_prefix'] + '/local-artifacts/aws-run.json', '--only-show-errors')
    print(json.dumps(run), flush=True)


if __name__ == '__main__':
    main()
