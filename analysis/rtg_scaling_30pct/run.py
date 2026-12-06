"""Evaluate immutable native sampling snapshots using a 30 percent assay allowance."""
import fcntl
import json
import os
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / 'rl_rtg_sweep_20261204'))
import sweep

root = Path.home() / 'cluster-results/local/medchem-rl/rtg-followup-20261206'
out = root / 'scaling-30pct'
out.mkdir(exist_ok=True)
with (out / 'supervisor.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = sweep.read(root / 'early-scaling-check/paired/plan.json')
    assert plan['split'] == 'validation' and len(plan['seeds']) == 5
    env = dict(os.environ)
    env['TINKER_API_KEY'] = (Path.home()/'.config/tinker/api-key').read_text().strip()
    sweep.save(out/'plan.json', plan)
    command = [str(here/'evaluate.py'), '--config', str(here/'config.json'),
               '--output', str(out/'paired'), '--plan', str(out/'plan.json')]
    if not (out/'paired/complete.json').exists():
        ok = sweep.run_child(out, command, out/'paired', '30pct_paired_validation', env)
        if not ok:
            raise SystemExit(1)
    sweep.save(out/'monitor.json', dict(status='complete', comparison='paired/comparison.json'))
