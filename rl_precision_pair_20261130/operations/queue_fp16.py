"""Instance-owned sequential handoff; the two frozen experiments stay isolated."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

prefix, first_pid, bundle_sha = sys.argv[1:]
first_pid = int(first_pid)
first = Path('/opt/medchem-precision-pair')
second = Path('/opt/medchem-precision-pair-fp16')
ENV = dict(os.environ, AWS_REGION='us-east-1', AWS_DEFAULT_REGION='us-east-1')
claimed = False


def command(*args, **kwargs):
    return subprocess.run(args, env=ENV, check=True, **kwargs)


def publish(phase, **kwargs):
    value = dict(phase=phase, time=time.time(), first_precision='fp32', next_precision='fp16', **kwargs)
    command('aws', 's3', 'cp', '-', prefix + '/queue-status.json', '--only-show-errors',
            input=json.dumps(value), text=True)
    print(json.dumps(value), flush=True)


def main():
    global claimed
    proc = Path('/proc') / str(first_pid) / 'cmdline'
    expected = proc.read_bytes()
    assert b'bash\x00run.sh\x00' in expected and expected.endswith(b'fp32\x00'), expected
    assert not second.exists(), 'Never overwrite a prior FP16 attempt'
    publish('waiting_for_fp32', fp32_launcher_pid=first_pid)
    while True:
        try:
            if proc.read_bytes() != expected:
                break
        except FileNotFoundError:
            break
        time.sleep(2)
    # The first worker's exit trap schedules shutdown one minute after archiving.
    # Claim the already authorized second run immediately and establish its bound.
    subprocess.run(['shutdown', '-c'], check=False)
    command('shutdown', '-h', '+1440')
    claimed = True
    timer = dict(x.split('=', 1) for x in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
    assert timer['MODE'] == 'poweroff' and 23.9*3600 < int(timer['USEC'])/1e6-time.time() <= 24*3600
    receipt = first / 'snapshot-receipt.json'
    if not receipt.exists():
        command('/opt/medchem-precision-pair-venv/bin/python', str(first / 'archive.py'), prefix + '/fp32')
    assert json.loads(receipt.read_text())['full_s3_readback_verified']
    publish('starting_fp16', shutdown_usec=int(timer['USEC']),
            fp32_exit_code=int((first / 'results/driver-exit-code.txt').read_text()))
    second.mkdir()
    bundle = first / 'bundle.tar.gz'
    assert hashlib.sha256(bundle.read_bytes()).hexdigest() == bundle_sha
    command('tar', '-xzf', str(bundle), '-C', str(second))
    # Keep every scientific source byte frozen. Only resolve the launcher's work
    # directory and venv to the second experiment's distinct filesystem paths.
    launcher = (second / 'run.sh').read_text()
    assert launcher.count('cd /opt/medchem-precision-pair\n') == 1
    launcher = launcher.replace('cd /opt/medchem-precision-pair\n', 'cd /opt/medchem-precision-pair-fp16\n')
    launcher = launcher.replace('/opt/medchem-precision-pair-venv', '/opt/medchem-precision-pair-fp16-venv')
    (second / 'results').mkdir()
    resolved = second / 'results/launch-fp16.sh'
    resolved.write_text(launcher)
    with (second / 'setup.log').open('w') as log:
        worker = subprocess.run(['bash', str(resolved), prefix, 'fp16'], cwd=second,
                                env=ENV, stdout=log, stderr=subprocess.STDOUT)
    if worker.returncode:
        command('aws', 's3', 'cp', str(second / 'setup.log'), prefix + '/fp16/setup-failure.log', '--only-show-errors')
    publish('finished', fp16_exit_code=worker.returncode)
    return worker.returncode


try:
    result = main()
except BaseException as exc:
    try:
        publish('handoff_failed', type=type(exc).__name__, error=str(exc), fp16_claimed=claimed)
    finally:
        if claimed:
            command('shutdown', '-h', '+1')
    raise
else:
    sys.exit(result)
