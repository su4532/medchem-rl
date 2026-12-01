import hashlib
import json
import os
from pathlib import Path
import subprocess

root=Path(__file__).resolve().parents[1]
repo=root.parent
record=root/'aws-run.json'
state=json.loads(record.read_text())
assert state.get('command_id')
assert not state.get('controller_pid'),'Inspect the existing controller before restarting'
for name,sha in state['local_sources'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha,name
python=repo/'pilot/.venv/bin/python'
cmd=['/usr/bin/caffeinate','-i',str(python),str(repo/'harness/isolated_codex.py'),
     '--state-dir',str(repo/'.benchmark-codex-state/elite-gepa-recovery-20261126'),
     '--exclude-instructions','--',str(python),str(root/'controller.py')]
with (root/'controller.log').open('ab') as log:
    p=subprocess.Popen(cmd,cwd=str(repo),env=dict(os.environ,AWS_REGION='us-east-1',
        AWS_DEFAULT_REGION='us-east-1',AWS_PAGER='',PYTHONUNBUFFERED='1'),
        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
state.update(controller_pid=p.pid,controller_command=cmd,status='running')
record.write_text(json.dumps(state,indent=2)+'\n')
print('Controller PID:',p.pid)
