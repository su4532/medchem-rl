"""Deploy this bounded evaluation to its already recorded task instance."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import time
from finalize import aws, ENV, OP, ROOT, save


def short_command(iid, command):
    cid = aws('ssm', 'send-command', '--instance-ids', iid, '--document-name', 'AWS-RunShellScript',
        '--parameters', json.dumps(dict(commands=[command], executionTimeout=['120'])),
        '--query', 'Command.CommandId', '--output', 'text').stdout.strip()
    for _ in range(40):
        result = json.loads(aws('ssm', 'get-command-invocation', '--instance-id', iid,
                                '--command-id', cid).stdout)
        if result['Status'] not in ('Pending', 'InProgress', 'Delayed'):
            assert result['Status'] == 'Success', result
            return result
        time.sleep(3)
    raise TimeoutError('Preflight SSM command did not finish')


def main():
    run = json.loads((OP / 'aws-run.json').read_text())
    iid = run['instance_id']; prefix = run['s3_prefix']
    row = json.loads(aws('ec2', 'describe-instances', '--instance-ids', iid,
                         '--query', 'Reservations[0].Instances[0]').stdout)
    tags = {t['Key']: t['Value'] for t in row['Tags']}
    assert tags['owner'] == 'claude' and tags['Name'] == run['name']
    assert row['State']['Name'] == 'running' and row['InstanceType'] == 'g7e.2xlarge'
    run.update(root_volume_id=row['BlockDeviceMappings'][0]['Ebs']['VolumeId'],
               launch_time=row['LaunchTime'], availability_zone=row['Placement']['AvailabilityZone'])
    save(OP / 'aws-run.json', run)
    preflight = short_command(iid, 'nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader\nfree -m\ndf -h / /opt/dlami/nvme\nfor p in /AGENTS.md /opt/AGENTS.md; do if [ -f "$p" ]; then cat "$p"; fi; done')
    save(OP / 'preflight.json', preflight)
    assert 'RTX PRO 6000' in preflight['StandardOutputContent']
    timer = short_command(iid, 'cat /run/systemd/shutdown/scheduled')
    fields = dict(x.split('=', 1) for x in timer['StandardOutputContent'].splitlines())
    assert fields['MODE'] == 'poweroff' and 5400 < int(fields['USEC']) / 1e6 - time.time() < 7500
    run['shutdown_timer'] = dict(verified=True, usec=int(fields['USEC']),
        shutdown_utc=datetime.fromtimestamp(int(fields['USEC']) / 1e6, timezone.utc).isoformat())
    sha = (OP / 'bundle-sha256.txt').read_text().strip()
    script = '\n'.join(['set -euo pipefail', 'mkdir -p /opt/medchem-rl-eval100',
        'cd /opt/medchem-rl-eval100',
        'aws s3 cp ' + shlex.quote(prefix + '/code/bundle.tar.gz') + ' bundle.tar.gz --only-show-errors',
        'python3 -c ' + shlex.quote('import hashlib; assert hashlib.sha256(open("bundle.tar.gz","rb").read()).hexdigest()==' + repr(sha)),
        'tar -xzf bundle.tar.gz',
        'if bash operations/eval100-recovery/run.sh ' + shlex.quote(prefix) + ' > setup.log 2>&1; then tail -5 setup.log; else code=$?; aws s3 cp setup.log ' + shlex.quote(prefix + '/setup-failure.log') + ' --only-show-errors || true; tail -60 setup.log; exit "$code"; fi'])
    (OP / 'remote-command.sh').write_text(script + '\n')
    run['command_id'] = aws('ssm', 'send-command', '--instance-ids', iid,
        '--document-name', 'AWS-RunShellScript', '--parameters',
        json.dumps(dict(commands=['bash -lc ' + shlex.quote(script)], executionTimeout=['7800'])),
        '--cloud-watch-output-config', 'CloudWatchOutputEnabled=true,CloudWatchLogGroupName=/claude/ec2',
        '--query', 'Command.CommandId', '--output', 'text').stdout.strip()
    run['status'] = 'evaluation_starting'
    save(OP / 'aws-run.json', run)
    with (OP / 'finalizer.log').open('ab') as f:
        process = subprocess.Popen(['/usr/bin/caffeinate', '-i', str(ROOT.parent / 'pilot/.venv/bin/python'),
                                    str(OP / 'finalize.py')], cwd=ROOT, env=ENV,
                                   stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    run['finalizer_pid'] = process.pid
    save(OP / 'aws-run.json', run)
    aws('s3', 'cp', str(OP / 'aws-run.json'), prefix + '/local-artifacts/aws-run.json', '--only-show-errors')
    print(json.dumps(run), flush=True)


if __name__ == '__main__':
    main()
