"""Exercise both interlock failures and the restart sequence with a fake service manager."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,tempfile,time

here=Path(__file__).resolve().parent

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def dump(path,d):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(d))

def execute(root,env,ok=False):
    assert shutil.which('systemctl',path=env['PATH'])==str(root/'systemctl')
    r=subprocess.run(['/bin/bash','resume.sh'],cwd=root,env=env,text=True,timeout=12,capture_output=True)
    if not ok:
        assert r.returncode and not (root/'events').exists()
    else:
        assert r.returncode==0,(r.stderr,r.stdout)
        events=(root/'events').read_text().splitlines()
        assert events==['medchem-length-from350.service']
        assert json.loads((root/'RESUMED').read_text())['phase']=='resumed'

with tempfile.TemporaryDirectory() as tmp:
    base=Path(tmp)
    root=base/'workspace'/here.name
    root.mkdir(parents=True)
    orig=root.parent/'rl_multitarget20_ppo400_20261223'
    pilot=root.parent/'rl_length_pilot_20261225'
    (base/'.venv/bin').mkdir(parents=True)
    (base/'.venv/bin/python').symlink_to(sys.executable)
    for s in ['resume.sh','evaluate.py','plan.json','paused.json']:shutil.copy(here/s,root/s)
    dump(orig/'results/resume.json',json.loads((root/'paused.json').read_text()))
    dump(pilot/'results/progress.json',{})
    (orig/'results/run.lock').touch()
    branch=root.parent/'rl_length_from350_20261225'
    old=json.loads((root/'paused.json').read_text())
    dump(branch/'results/resume.json',old)
    dump(branch/'continue_training.py',{})
    dump(pilot/'tail_cost.py',{})
    dump(branch/'plan.json',dict(origin=old,source_sha256=sha(branch/'continue_training.py'),cost_sha256=sha(pilot/'tail_cost.py')))
    audit=dict(plan=sha(branch/'plan.json'),negative_cutoffs=38,cutoffs=38,neutral_fixed=16,positive_reversed=0,native_guard=True,optimizer_simulated=True)
    dump(branch/'verified.json',audit)
    (root/'systemctl').write_text('''#!/bin/bash
set -eu
if [[ "$2" == enable ]]; then
 echo "$4" >> events
 if [[ "$4" == medchem-length-from350.service ]]; then
   echo '{"phase":"sampling_training","at":9,"updates":350}' > ../rl_length_from350_20261225/results/progress.json
 else
   echo '{"phase":"queued","at":9,"original_updates":350}' > ../rl_length_pilot_20261225/results/progress.json
 fi
fi
''')
    (root/'flock').write_text('#!/bin/sh\nexit 1\n')
    for name in ('flock','systemctl'):(root/name).chmod(0o700)
    env=dict(PATH=str(root)+':/usr/bin:/bin')
    execute(root,env)
    plan=json.loads((root/'plan.json').read_text())
    arm=dict(metrics=dict(n=64),targets={l:dict(episodes=[dict(seed=v) for v in plan['seeds'][l]]) for l in plan['heldout']})
    report=dict(panels={k:arm for k in ['base_adjusted','ppo_reference']})
    dump(root/'results/report.json',report)
    dump(root.parent/'rl_effort_match_20261225/results/calibrated.json',{})
    dump(root/'evaluation-plan.json',dict(levels={'base':.58},selection_sha256=sha(root.parent/'rl_effort_match_20261225/results/calibrated.json'),
        evaluator_sha256=sha(root/'evaluate.py'),plan_sha256=sha(root/'plan.json')))
    dump(root/'results/VERIFIED',dict(replayed=128,adjusted=64,report_sha256=sha(root/'results/report.json'),
        plan_sha256=sha(root/'evaluation-plan.json'),timestamp=1))
    dump(root/'results/report.json',{})
    execute(root,env)
    dump(root/'results/report.json',report)
    dump(branch/'verified.json',dict(audit,negative_cutoffs=37))
    execute(root,env)
    dump(branch/'verified.json',audit)
    (root/'STOP').touch()
    execute(root,env)
    (root/'STOP').unlink()
    execute(root,env,True)
    execute(root,env,True)
    assert len((root/'events').read_text().splitlines())==1
    print('Missing verification, altered report, missed cutoff and STOP blocked. Only length-adjusted training resumed once in simulation.')
