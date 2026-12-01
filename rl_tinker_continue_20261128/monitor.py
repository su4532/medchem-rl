"""Compact local status stream for this one bounded run."""
import json
import os
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
last=None;printed=0.
while True:
    status=json.loads((ROOT/'status.json').read_text())
    progress=json.loads((ROOT/'progress.json').read_text())
    phase=status['phase'];folder=None
    if phase=='expanded_baseline':folder=ROOT/'results/baseline'
    elif phase=='evaluation':folder=ROOT/'results'/f"updates-{status['milestone']:03d}"
    elif 'group' in status:folder=ROOT/'results/train'/f"group-{status['group']:03d}"
    item=dict(phase=phase,updates=progress['updates'],groups=progress['completed_groups'])
    for k in ['group','milestone','error_type','error']:
        if k in status:item[k]=status[k]
    if folder:
        item['phase_episodes']=len(list(folder.glob('sample-*/result.json')))
        item['phase_decisions']=len(list(folder.glob('sample-*/turn-*.json')))
    now=time.time()
    key=(phase,progress['updates'],status.get('milestone'),status.get('group'))
    if key!=last or now-printed>=50:
        print(json.dumps(item),flush=True);last=key;printed=now
    if phase in ('complete','group_cap_reached','interrupted'):break
    try:os.kill(status['pid'],0)
    except ProcessLookupError:
        print(json.dumps(dict(error='worker exited without a terminal status',**item)),flush=True)
        break
    time.sleep(5)
