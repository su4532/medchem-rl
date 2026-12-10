"""Detached full-epoch continuation supervisor. No test evaluation or paid fallback.

Starts only the user-authorized full-epoch continuation. Writes atomic
status snapshots every 15 seconds. A sampling-only poisoned-client interruption
may resume once under the same counters and deadline; optimizer uncertainty
always blocks automatic resume. Never alters frozen code/config or expands caps.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from environment import digest, save
from train import ROOT, read


def inspect_run(folder):
    result = dict(run_dir=str(folder))
    for name in ['progress','usage','best','interruption','operation']:
        p = folder/f'{name}.json'
        if p.exists(): result[name] = read(p)
    metrics = [read(p) for p in sorted((folder/'training').glob('group-*/metrics.json'))]
    if metrics:
        result['training_groups'] = len(metrics)
        result['zero_reward_groups'] = sum(m['zero_reward_group'] for m in metrics)
        result['informative_groups'] = sum(m['optimizer_step'] for m in metrics)
    evaluations = {}
    for p in sorted((folder/'evaluations').glob('*/summary.json')):
        evaluations[p.parent.name] = read(p)['mean_elite_recall_percent']
    result['validation_recall_percent'] = {k:v for k,v in evaluations.items() if not k.startswith('probe-')}
    result['probe_recall_percent'] = {k:v for k,v in evaluations.items() if k.startswith('probe-')}
    turns = list(folder.glob('evaluations/*/*/sample-*/turn-*.json')) + list(folder.glob('training/*/sample-*/turn-*.json'))
    result['completed_model_turns'] = len(turns)
    result['last_turn_at'] = max((p.stat().st_mtime for p in turns), default=None)
    base = evaluations.get('base-validation')
    result['recommendation'] = ('Continue within frozen caps; validation result pending.' if base is None else
        'Preserve the best validation checkpoint; final test remains held out.')
    if metrics and all(m['zero_reward_group'] for m in metrics):
        result['recommendation'] = 'No elite discoveries yet: inspect exploration and campaign difficulty before any follow-up run.'
    if result.get('progress',{}).get('status') == 'no_signal':
        result['recommendation'] = 'Stopped for no usable credit differences; do not scale this setup without diagnosing sampling.'
    return result


def run_phase(base, phase, config):
    folder = base/phase; folder.mkdir(parents=True,exist_ok=True)
    args = [sys.executable,'-u',str(ROOT/'source/train.py'),'train','--config',str(config),'--run-dir',str(folder)]
    env = dict(os.environ)
    env['TINKER_API_KEY'] = (Path.home()/'.config/tinker/api-key').read_text().strip()
    for attempt in range(read(config)['automatic_restart_attempts']+1):
        with (folder/'runner.log').open('a') as log:
            child = subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env)
        while child.poll() is None:
            save(base/'monitor.json',dict(status='running',phase=phase,supervisor_pid=os.getpid(),worker_pid=child.pid,
                updated_at=time.time(),attempt=attempt,**inspect_run(folder)))
            time.sleep(15)
        snapshot = inspect_run(folder)
        error = snapshot.get('interruption',{}).get('reason','').lower()
        retry = child.returncode != 0 and attempt < read(config)['automatic_restart_attempts'] and any(word in error for word in ['poisoned','expired','timed out','connection','timeout','retrieve_futures'])
        save(base/'monitor.json',dict(status='retrying' if retry else 'phase_finished',phase=phase,
            supervisor_pid=os.getpid(),worker_pid=child.pid,exit_code=child.returncode,updated_at=time.time(),**snapshot))
        if not retry:return child.returncode,snapshot


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();base=args.output;base.mkdir(parents=True,exist_ok=True)
    with (base/'monitor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(base/'launch.json',dict(started_at=time.time(),supervisor_pid=os.getpid(),
            configs={'multicampaign.json':digest(ROOT/'multicampaign.json')},
            test_evaluation=False,authorization='User authorized full training Dec3; no four-hour or small token limit. One full pass over 98 reachable campaigns.'))
        run_phase(base,'full',ROOT/'multicampaign.json')
        current=read(base/'monitor.json');current.update(supervisor_finished=True,finished_at=time.time());save(base/'monitor.json',current)


if __name__=='__main__':main()
