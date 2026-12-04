"""Locked paired validation confirmation -> gated one-time final test.

No training client, optimizer, checkpoint selection, or paid model is created.
Uses frozen sampler snapshots and the audited full-run observation transport.
A detached supervisor persists progress and retries transient sampling failures.
"""
import argparse
import asyncio
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
SOURCE=REPO/'rl_rtg_full_20261203/source'
sys.path.insert(0,str(SOURCE))
from environment import digest, save
from train import Meter, aggregate, baseline_episode, load_panel, read


def paired_comparison(arms,draws=20000,seed=20261203):
    indexed={arm:{(r['environment_id'],r['seed']):r for r in records} for arm,records in arms.items()}
    for arm,records in arms.items():
        if len(indexed[arm])!=len(records):raise ValueError('Duplicate paired episode')
    if set(indexed['base'])!=set(indexed['selected']):raise ValueError('Unpaired episode sets')
    environments=sorted({e for e,s in indexed['base']})
    deltas=[];per=[]
    for eid in environments:
        keys=sorted(k for k in indexed['base'] if k[0]==eid)
        values=[indexed['selected'][k]['elite_recall_percent']-indexed['base'][k]['elite_recall_percent'] for k in keys]
        deltas.append(values)
        per.append(dict(environment_id=eid,repeats=len(values),recall_change_pp=float(np.mean(values))))
    if len({len(v) for v in deltas})!=1:raise ValueError('Unequal repeats across campaigns')
    matrix=np.asarray(deltas);rng=np.random.default_rng(seed);n,repeats=matrix.shape
    clusters=rng.integers(n,size=(draws,n));episodes=rng.integers(repeats,size=(draws,n,repeats))
    means=matrix[clusters[:,:,None],episodes].mean(axis=(1,2))
    point=float(matrix.mean());interval=np.quantile(means,[.025,.975]).tolist()
    return dict(base=aggregate(arms['base']),selected=aggregate(arms['selected']),
        recall_change_pp=point,paired_hierarchical_bootstrap95=interval,per_environment=per,
        confirmation_pass=point>0,
        uncertainty='Paired hierarchical bootstrap: resample campaigns, then paired seeds within campaigns. Ten campaigns; descriptive uncertainty only. Validation is still the selection set, not an independent test.')


def freeze(output,plan):
    parent=Path(plan['parent_run']);experiment=read(parent/'experiment.json')
    progress=read(parent/'progress.json');samplers=read(parent/'sampler-paths.json')
    if plan['policies']!={'base':progress['initial_checkpoint'],'selected':progress['best']['checkpoint']}:
        raise ValueError('Policies differ from preselected training checkpoints')
    if any(plan['sampler_paths'][p]!=samplers[p] for p in plan['policies'].values()):
        raise ValueError('Sampler snapshot mismatch')
    old_seed=experiment['configuration']['seed']+2000000
    training_seeds={experiment['configuration']['seed']+100000+g*100+i for g in range(98) for i in range(8)}
    val=plan['validation_seeds'];test=plan['test_seeds']
    if len(set(val))!=plan['repeats'] or len(set(test))!=plan['repeats'] or set(val)&set(test) or old_seed in val or (set(val)|set(test))&training_seeds:
        raise ValueError('Evaluation seeds overlap or have incorrect repeats')
    for name,expected in experiment['sources'].items():
        if digest(SOURCE/name)!=expected:raise ValueError('Frozen training transport drift: '+name)
    panel=REPO/'rl_rtg_full_20261203/panel'
    if digest(panel/'manifest.json')!=experiment['panel_manifest_sha256'] or digest(panel/'splits.json')!=experiment['splits_sha256']:
        raise ValueError('Frozen input/split drift')
    meta=dict(plan=plan,plan_sha256=digest(HERE/'plan.json'),parent_experiment_sha256=digest(parent/'experiment.json'),
        source_sha256=digest(Path(__file__)),training_sources=experiment['sources'])
    path=output/'experiment.json'
    if path.exists() and read(path)!=meta:raise ValueError('Locked evaluation drift')
    save(path,meta)


def export_phase(output,phase,arms,plan):
    result=paired_comparison(arms,plan['bootstrap_repeats'],plan['bootstrap_seed'])
    result.update(phase=phase,checkpoint_locked_before_evaluation=plan['policies'],
        test_gate='Positive fresh-seed validation macro difference; no parameter or checkpoint changes',
        note='All output/protocol failures remain in means; displayed compounds never count as assayed.')
    save(output/phase/'comparison.json',result)
    with (output/phase/'episodes.csv').open('w',newline='') as f:
        fields=['arm','environment_id','seed','elite_count','elite_recovered','elite_recall_percent','measurements','termination']
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore',lineterminator='\n');writer.writeheader()
        writer.writerows(dict(arm=arm,**r) for arm,records in arms.items() for r in records)
    return result


def plot(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    phases=[p for p in ['validation','test'] if (output/p/'comparison.json').exists()]
    if not phases:return
    fig,axes=plt.subplots(1,len(phases),figsize=(6*len(phases),4.5),squeeze=False)
    for ax,phase in zip(axes[0],phases):
        d=read(output/phase/'comparison.json');values=[d[a]['mean_elite_recall_percent'] for a in ['base','selected']]
        bars=ax.bar(['Untrained','Selected checkpoint'],values,color=['#969696','#3d847b'],width=.6)
        ax.bar_label(bars,labels=[f'{v:.2f}%' for v in values],padding=4)
        ax.set_ylim(0,max(5,max(values)*1.3));ax.set_ylabel('Mean elite recall (%)')
        ax.set_title(f'{phase.title()}: 10 campaigns × 5 fresh seeds')
        lo,hi=d['paired_hierarchical_bootstrap95']
        ax.set_xlabel(f"Paired change: {d['recall_change_pp']:+.2f} pp\n95% hierarchical bootstrap: [{lo:+.2f}, {hi:+.2f}] pp")
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Fixed 5% assay allowance · checkpoint locked before confirmation',fontsize=12)
    fig.tight_layout();fig.savefig(output/'confirmation.png',dpi=180);plt.close(fig)


async def worker(output,plan):
    import tinker
    from provider import Backend
    freeze(output,plan);parent=Path(plan['parent_run'])
    config=dict(read(parent/'experiment.json')['configuration']);config.update(group_size=plan['concurrency'],wall_hours=None,max_sample_calls=None,max_completion_tokens=None)
    rows,pools,splits=load_panel(REPO/'rl_rtg_full_20261203/panel')
    meter=Meter(output/'usage.json',config);backend=Backend(config,meter)
    backend.sampler_paths=dict(plan['sampler_paths'])
    caps=(await meter.wait(tinker.RestClient().get_server_capabilities())).model_dump(mode='json')
    if plan['model'] not in str(caps):raise RuntimeError('Free model not advertised; no paid fallback')
    storage=(await meter.wait(tinker.AdminClient().get_current_checkpoint_storage_usage())).model_dump(mode='json')
    if storage['effective_rate_usd_per_gigabyte_month']!=0:raise RuntimeError('Storage plan is not free')
    save(output/'access.json',dict(free_model_advertised=True,storage_rate=0,
        runtime={n:importlib.metadata.version(n) for n in ['tinker','tml-renderers','torch','numpy']}))
    backend.service=tinker.ServiceClient(display_name='Medchem locked five-seed confirmation and test')
    success=False
    try:
        for phase in ['validation','test']:
            if phase=='test':
                confirmation=read(output/'validation/comparison.json')
                if not confirmation['confirmation_pass']:
                    save(output/'decision.json',dict(status='validation_not_confirmed',next_action='Keep test untouched. Diagnose lower-rate continuation from the preserved checkpoint; do not report selected one-seed peak as proven improvement.'))
                    success=True;return
            final=output/phase/'comparison.json'
            if final.exists():continue
            seeds=plan['validation_seeds'] if phase=='validation' else plan['test_seeds']
            clients={arm:await backend.sampler_at(checkpoint) for arm,checkpoint in plan['policies'].items()}
            save(output/'phase.json',dict(phase=phase,expected_episodes_per_arm=len(splits[phase])*len(seeds),updated_at=time.time()))
            jobs=[];labels=[]
            for eid in splits[phase]:
                for arm,checkpoint in plan['policies'].items():
                    labels.append(arm)
                    jobs.append(backend.batch(clients[arm],output/phase/arm/eid,seeds,checkpoint,rows[eid],pools[eid]))
            batches=await asyncio.gather(*jobs,return_exceptions=True)
            arms={'base':[],'selected':[]}
            for arm,batch in zip(labels,batches):
                if isinstance(batch,BaseException):raise batch
                arms[arm].extend(batch[0])
            if any(len(v)!=len(splits[phase])*len(seeds) for v in arms.values()):raise ValueError('Incomplete phase')
            export_phase(output,phase,arms,plan);plot(output)
        save(output/'decision.json',dict(status='evaluation_complete',next_action='Inspect the locked held-out test comparison and uncertainty before claiming improvement or defining any new experiments.'))
        success=True
    finally:await backend.close(success)


def snapshot(output):
    result={}
    for name in ['phase','usage','decision']:
        p=output/f'{name}.json'
        if p.exists():result[name]=read(p)
    for phase in ['validation','test']:
        episodes=list((output/phase).glob('*/*/sample-*/result.json'))
        turns=list((output/phase).glob('*/*/sample-*/turn-*.json'))
        result[phase]=dict(completed_episodes=len(episodes),expected_episodes=100,completed_model_turns=len(turns))
        p=output/phase/'comparison.json'
        if p.exists():
            d=read(p);result[phase].update(base_recall=d['base']['mean_elite_recall_percent'],selected_recall=d['selected']['mean_elite_recall_percent'],change_pp=d['recall_change_pp'],interval=d['paired_hierarchical_bootstrap95'])
    return result


def supervise(output,plan):
    with (output/'monitor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        env=dict(os.environ);env['TINKER_API_KEY']=(Path.home()/'.config/tinker/api-key').read_text().strip()
        for attempt in range(plan['automatic_restarts']+1):
            with (output/'runner.log').open('a') as log:
                child=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--worker','--output',str(output)],env=env,stdout=log,stderr=subprocess.STDOUT)
            while child.poll() is None:
                save(output/'monitor.json',dict(status='running',supervisor_pid=os.getpid(),worker_pid=child.pid,attempt=attempt,updated_at=time.time(),**snapshot(output)))
                time.sleep(15)
            error=read(output/'interruption.json').get('reason','').lower() if (output/'interruption.json').exists() else ''
            retry=child.returncode!=0 and attempt<plan['automatic_restarts'] and any(s in error for s in ['poisoned','expired','timeout','timed out','connection','retrieve_futures'])
            save(output/'monitor.json',dict(status='retrying' if retry else 'finished' if child.returncode==0 else 'failed',exit_code=child.returncode,supervisor_pid=os.getpid(),updated_at=time.time(),**snapshot(output)))
            if not retry:return


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--worker',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True);plan=read(HERE/'plan.json')
    if args.worker:
        try:asyncio.run(worker(args.output,plan))
        except BaseException as exc:
            save(args.output/'interruption.json',dict(type=type(exc).__name__,reason=str(exc),at=time.time()));raise
    else:
        freeze(args.output,plan);supervise(args.output,plan)


if __name__=='__main__':main()
