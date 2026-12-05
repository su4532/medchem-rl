"""Prioritize locked confirmation/replication over further exploratory screens.

Imports immutable old workers; never changes their sources/configs/receipts.
Checkpoint recovery is exactly the audited parent's weights+optimizer recovery.
"""
import argparse
import asyncio
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];OLD=REPO/'rl_rtg_sweep_20261204'
sys.path.insert(0,str(OLD));sys.path.insert(0,str(OLD/'source'))
import sweep
from evaluate import compare
from environment import save,digest
from train import read


def matching(pid,needle):
    try:return needle in Path(f'/proc/{pid}/cmdline').read_bytes().decode().replace('\0',' ')
    except FileNotFoundError:return False


def stop_exploration(plan,output):
    receipt=output/'takeover.json'
    if receipt.exists():return
    parent=plan['old_supervisor_pid'];worker=plan['parked_worker_pid']
    expected=str(OLD/'sweep.py')
    before=read(Path(plan['parked_run'])/'progress.json')
    if matching(parent,expected):os.kill(parent,signal.SIGTERM)
    if matching(worker,expected):
        # SIGINT lets asyncio close the provider and journal any cancelled attempt.
        # A future resume always restores the last committed weights AND optimizer.
        os.kill(worker,signal.SIGINT)
        for _ in range(40):
            if not matching(worker,expected):break
            time.sleep(1)
        if matching(worker,expected):raise RuntimeError('Current worker did not shut down gracefully; no duplicate launched')
    save(receipt,dict(at=time.time(),previous_progress=before,parked_run=plan['parked_run'],
        reason='User approved prioritizing confirmation/replication over more screens; old queue and worker parked resumably, immutable sources/configurations retained.'))


def evaluate(root,config,dest,policies,samplers,seeds,phase,env,split='validation'):
    return sweep.eval_job(root,config,dest,policies,samplers,split,seeds,phase,env)


def supervisor(output):
    output.mkdir(parents=True,exist_ok=True)
    with (output/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=read(HERE/'plan.json');config=OLD/'configs/10pct_progress_bonus.json'
        meta=dict(plan=plan,plan_sha256=digest(HERE/'plan.json'),source_sha256=digest(Path(__file__)),
            replication_config_sha256=digest(HERE/'replication.json'),parent_sweep_sha256=digest(OLD/'sweep.py'),parent_evaluator_sha256=digest(OLD/'evaluate.py'),
            training_sources={p.name:digest(p) for p in sorted((OLD/'source').glob('*.py'))})
        if (output/'experiment.json').exists() and read(output/'experiment.json')!=meta:raise ValueError('Priority protocol drift')
        save(output/'experiment.json',meta)
        env=dict(os.environ);env['TINKER_API_KEY']=(Path.home()/'.config/tinker/api-key').read_text().strip()
        stop_exploration(plan,output)
        base=plan['initial_checkpoint'];selected=plan['selected_checkpoint'];policies=dict(base=base,selected=selected)
        elite=plan['elite_only_checkpoint'];policies['elite_only']=elite
        samplers={base:plan['initial_sampler'],selected:plan['selected_sampler'],elite:plan['elite_only_sampler']}
        first=output/'early-confirmation'
        if not evaluate(output,config,first,policies,samplers,plan['early_confirmation_seeds'],'early_fresh_seed_confirmation',env):return
        arms={a:[read(f) for f in (first/a).glob('*/sample-*/result.json')] for a in policies}
        first_result=compare(dict(base=arms['base'],selected=arms['selected']))
        versus_elite=compare(dict(base=arms['elite_only'],selected=arms['selected']))
        save(first/'comparison.json',first_result);save(first/'bonus-vs-elite-only.json',versus_elite)
        if not first_result['confirmation_pass'] or not versus_elite['confirmation_pass']:
            save(output/'decision.json',dict(status='early_signal_not_confirmed',comparison=first_result,next_action='No replication/full-pass promotion/new holdout. Review controls and uncertainty before spending on more training.'))
            sweep.status(output,'complete_early_signal_not_confirmed');return
        replication=output/'replication-8-campaigns';rc=read(HERE/'replication.json')
        sweep.initialize(replication,rc,dict(initial_checkpoint=base,initial_sampler=plan['initial_sampler']))
        if not (replication/'evaluations/base-validation/summary.json').exists():
            # Inferential settings match by wire; training seed differs. Five evaluation seeds match exactly.
            sweep.cache_baseline(replication,rc,dict(initial_checkpoint=base),first/'base')
        if read(replication/'progress.json')['status'] not in sweep.DONE:
            command=[str(OLD/'sweep.py'),'--worker','--config',str(HERE/'replication.json'),'--output',str(replication)]
            if not sweep.run_child(output,command,replication,'second_training_seed_8_campaign_replication',env):return
        end=read(replication/'evaluations/group-008/summary.json')['mean_elite_recall_percent']
        baseline=read(replication/'evaluations/base-validation/summary.json')['mean_elite_recall_percent']
        save(output/'replication-comparison.json',dict(base_recall_percent=baseline,replication_recall_percent=end,gain_pp=end-baseline,
            scope='Second training-sampling seed, same first eight campaigns and same evaluation seeds as early confirmation. Same zero-update initialization; one additional training seed, not an independent dataset.'))
        if end<=baseline:
            save(output/'decision.json',dict(status='early_signal_not_replicated',next_action='New holdout remains unused. Full-pass promotion deferred; inspect matched controls before more training.'))
            sweep.status(output,'complete_replication_not_positive');return
        promoted=output/'full-pass'
        if not (promoted/'configuration.json').exists():
            temp=output/'full-pass.preparing'
            if temp.exists():raise RuntimeError('Partial promotion setup needs inspection; no duplicate training')
            sweep.prepare_promotion(Path(plan['selected_run']),temp,read(config),dict(initial_checkpoint=base,initial_sampler=plan['initial_sampler']))
            temp.rename(promoted)
        pc=promoted/'configuration.json'
        if read(promoted/'progress.json')['status'] not in sweep.DONE:
            if not sweep.run_child(output,[str(OLD/'sweep.py'),'--worker','--config',str(pc),'--output',str(promoted)],promoted,'confirmed_bonus_full_pass',env):return
        p=read(promoted/'progress.json');best=p['best']['checkpoint'];native=read(promoted/'sampler-paths.json')
        policies=dict(base=base,selected=best);samplers={k:native[k] for k in set(policies.values())}
        final=output/'final-confirmation'
        if not evaluate(output,pc,final,policies,samplers,plan['final_confirmation_seeds'],'locked_final_fresh_seed_confirmation',env):return
        if not read(final/'comparison.json')['confirmation_pass']:
            save(output/'decision.json',dict(status='full_pass_not_confirmed',next_action='New holdout remains unused.'))
            sweep.status(output,'complete_full_pass_not_confirmed');return
        test=output/'new-holdout'
        if not evaluate(output,pc,test,policies,samplers,plan['test_seeds'],'once_only_locked_new_holdout',env,split='test'):return
        save(output/'decision.json',dict(status='complete',test=read(test/'comparison.json'),
            caveat='Full-pass model has one training seed; second-seed replication covers the matched eight-campaign early protocol only. Positive point-estimate gates are not significance tests.'))
        sweep.status(output,'complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    try:supervisor(a.output)
    except BaseException as exc:
        save(a.output/'interruption.json',dict(type=type(exc).__name__,reason=str(exc),at=time.time()));raise
