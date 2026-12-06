"""Detached, resumable, serial free-Inkling sweep and validation-gated promotion.

No paid fallback. Single supervisor lock. New holdout used once only after
fresh-seed confirmation. Every candidate starts at the zero-update parent.
"""
import argparse
import asyncio
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tarfile
import hashlib

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'source'))
from environment import save,digest
from train import Experiment,configured_rows,unreachable_training,load_panel,read,aggregate,validate_config
from evaluate import receipt

DONE={'epoch_complete','target_updates','group_cap'}
TRANSIENT=('poisoned','expired','timeout','timed out','connection','retrieve_futures','service unavailable','429','502','503','504','econnreset','temporarily unavailable')


def status(root,phase,**extra):
    state=dict(status='running',phase=phase,supervisor_pid=os.getpid(),updated_at=time.time(),**extra)
    if 'run_dir' in extra:
        run=Path(extra['run_dir'])
        for name in ['progress','operation','usage']:
            if (run/f'{name}.json').exists():state[name]=read(run/f'{name}.json')
        state['completed_episodes']=sum(1 for _ in run.glob('**/result.json'))
    save(root/'monitor.json',state)


def run_child(root,command,folder,phase,environment):
    folder.mkdir(parents=True,exist_ok=True)
    history=folder/'launch-history.json';launches=read(history) if history.exists() else []
    for attempt in range(4):
        with (folder/'runner.log').open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',*command],env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        launches.append(dict(pid=child.pid,at=time.time(),attempt=attempt,command=command));save(history,launches)
        while child.poll() is None:
            status(root,phase,run_dir=str(folder),worker_pid=child.pid,attempt=attempt)
            time.sleep(15)
        if child.returncode==0:return True
        error=read(folder/'interruption.json') if (folder/'interruption.json').exists() else dict(reason='See runner.log')
        retry=attempt<3 and any(t in error.get('reason','').lower() for t in TRANSIENT)
        status(root,'retrying' if retry else 'job_failed',run_dir=str(folder),error=error,exit_code=child.returncode)
        if not retry:return False
    return False


def initialize(run,c,plan):
    run.mkdir(parents=True,exist_ok=True)
    if not (run/'progress.json').exists():
        save(run/'progress.json',dict(checkpoint=plan['initial_checkpoint'],initial_checkpoint=plan['initial_checkpoint'],completed_groups=0,updates=0,zero_signal_groups=0,last_validated_group=-1,status='running'))
        save(run/'sampler-paths.json',{plan['initial_checkpoint']:plan['initial_sampler']})


def baseline_key(c):
    # Only inference settings determine elite recall; auxiliary label handled on reuse.
    keys=['assay_budget_percent','strategy_hint','effort','temperature','top_p','top_k','max_new_tokens','max_sequence_tokens','seed','evaluation_seed_offset','eval_repeats']
    return json.dumps({k:c.get(k) for k in keys},sort_keys=True)


def adjusted_result(r,c,pools,rows):
    r=dict(r);weight=c.get('auxiliary_progress_weight',0)
    elite=r.get('elite_training_reward',r['training_reward']-r.get('auxiliary_reward',0))
    if weight:
        data=pools[r['environment_id']];row=rows[r['environment_id']]
        exact={n['id']:n['measurement']['p_activity'] for n in data['nodes'] if n['measurement'].get('relation','=')=='=' and n['measurement'].get('p_activity') is not None}
        gap=max(exact.values())-exact[row['start_id']]
        aux=weight*r['pactivity_gain']/gap if gap>1e-10 else 0
        r.update(elite_training_reward=elite,auxiliary_reward=aux,training_reward=elite+aux)
    else:
        r.pop('elite_training_reward',None);r.pop('auxiliary_reward',None);r['training_reward']=elite
    return r


def cache_baseline(run,c,plan,source,source_config=None):
    """Validate every paired seed/budget/snapshot before reusing baseline scores."""
    if source_config is not None and baseline_key(c)!=baseline_key(source_config):raise ValueError('Baseline inference mismatch')
    rows,pools,splits=load_panel(HERE/'panel');rows=configured_rows(rows,pools,c)
    seeds=[c['seed']+2000000+c.get('evaluation_seed_offset',0)+i for i in range(c['eval_repeats'])]
    result_paths=list(source.glob('*/sample-*/result.json'))
    results=[read(p) for p in result_paths]
    selected=[r for r in results if r['seed'] in seeds and r['environment_id'] in splits['validation']]
    pairs={(r['environment_id'],r['seed']) for r in selected}
    expected={(e,s) for e in splits['validation'] for s in seeds}
    if len(selected)!=len(expected) or pairs!=expected:raise ValueError('Baseline seeds/count mismatch')
    if any(r['behavior_version']!=plan['initial_checkpoint'] or r['total_budget']!=rows[r['environment_id']]['total_budget'] for r in selected):raise ValueError('Baseline budget/policy mismatch')
    if source_config is None:
        # Cross-family cache: prove initial public payload, effort-rendered tokens,
        # sampling settings and active budget match the new inference condition.
        from provider import render
        from tml_renderers import renderers
        from common import observation
        from environment import Episode
        renderer=renderers.Inkling2(effort=c['effort'])
        selected_pairs={(r['environment_id'],r['seed']) for r in selected}
        for r,path in zip(results,result_paths):
            if (r['environment_id'],r['seed']) not in selected_pairs:continue
            original=read(path.parent/'turn-000.json')
            obs=observation(Episode(rows[r['environment_id']],pools[r['environment_id']]),[],c['contract'])
            if c.get('strategy_hint'):obs['task']+=' '+c['strategy_hint']
            messages,prompt,_=render(renderer,obs,c)
            if original['messages']!=messages or original['input_ids']!=prompt.to_ints():raise ValueError('Cached baseline public prompt/effort mismatch')
            params=original['sampling_params']
            if any(params[k]!=c[k] for k in ['temperature','top_p','top_k']) or params['max_tokens']!=c['max_new_tokens']:raise ValueError('Cached sampling settings mismatch')
    dest=run/'evaluations/base-validation';dest.mkdir(parents=True,exist_ok=True)
    for r in selected:
        adjusted=adjusted_result(r,c,pools,rows)
        save(dest/r['environment_id']/f"sample-{seeds.index(r['seed']):02d}"/'result.json',adjusted)
    summaries=[adjusted_result(r,c,pools,rows) for r in selected]
    save(dest/'summary.json',aggregate(summaries));save(dest/'receipt.json',dict(split='validation',checkpoint=plan['initial_checkpoint']))
    save(dest/'cache-provenance.json',dict(source=str(source),inference_key=baseline_key(c),
        source_receipt_sha256=digest(source/'receipt.json') if (source/'receipt.json').exists() else None,
        episodes=[dict(environment_id=r['environment_id'],seed=r['seed']) for r in selected],
        scope='Cached scores only; original wire evidence remains at source; optional auxiliary labels recomputed, elite metric unchanged.'))


def prepare_promotion(screen,dest,c,plan):
    p=read(screen/'progress.json');best=p['best'];label=best['label']
    if label=='base':raise ValueError('Cannot promote non-improving untrained policy')
    count=int(label.rsplit('-',1)[1]);checkpoint=best['checkpoint']
    rows,pools,splits=load_panel(HERE/'panel');rows=configured_rows(rows,pools,c)
    total=len(set(splits['train'])-unreachable_training(rows,pools,splits['train']))
    config=dict(c,max_groups=total,target_updates=total,eval_every_groups=10,probe_every_groups=5,
        evaluation='Same paired two-seed validation every ten groups, then fresh five-seed confirmation; selected checkpoint locked before new holdout.',caps_note='Complete one campaign pass after validation-selected screen; no arbitrary wall/token cap; free guards retained.')
    dest.mkdir(parents=True,exist_ok=True);save(dest/'configuration.json',config)
    samplers=read(screen/'sampler-paths.json')
    if checkpoint not in samplers:raise ValueError('Selected sampler missing')
    save(dest/'sampler-paths.json',{plan['initial_checkpoint']:plan['initial_sampler'],checkpoint:samplers[checkpoint]})
    metrics=read(screen/'training'/f'group-{count-1:03d}'/'metrics.json')
    np=dict(p,checkpoint=checkpoint,completed_groups=count,updates=metrics['updates'],last_validated_group=count,status='running',zero_signal_groups=0)
    save(dest/'progress.json',np);save(dest/'best.json',best)
    for g in range(count):
        src=screen/'training'/f'group-{g:03d}'
        # Refer to immutable completed prefix; never reuse rollouts after the selected checkpoint.
        (dest/'training').mkdir(exist_ok=True)
        (dest/'training'/src.name).symlink_to(src, target_is_directory=True)
    for label in ['base-validation',best['label']]:
        shutil.copytree(screen/'evaluations'/label,dest/'evaluations'/label)
    save(dest/'promotion.json',dict(source=str(screen),selected_before_continuation=best,completed_prefix=count,
        initial_checkpoint=plan['initial_checkpoint'],rule='Weights AND optimizer restored at selected checkpoint; only committed prefix retained; later screen trajectories discarded.'))
    return config


def compact_completed_screen(run):
    """Lossless archive of bulky wire evidence after the worker has exited.

    Metrics, episode results, credit and receipt JSON stay directly accessible.
    Hash every member, read back the archive, then remove original bulky files.
    Resumable incomplete training/evaluation is never compacted.
    """
    if read(run/'progress.json')['status'] not in DONE:raise ValueError('Cannot compact an active run')
    for folder in [*sorted((run/'training').glob('group-*')), *sorted((run/'evaluations').glob('*'))]:
        files=sorted(p for p in folder.rglob('*.json') if p.name.startswith(('turn-','raw-','request-')))
        if not files:continue
        index={str(p.relative_to(folder)):digest(p) for p in files}
        archive=folder/'wire-evidence.tar.gz';temporary=folder/'wire-evidence.pending.tar.gz'
        if archive.exists():
            saved=read(folder/'wire-evidence-index.json')
            if any(saved.get(name)!=value for name,value in index.items()):raise ValueError('Evidence archive collision')
        else:
            with tarfile.open(temporary,'w:gz',compresslevel=3) as tar:
                for p in files:tar.add(p,arcname=str(p.relative_to(folder)),recursive=False)
            with tarfile.open(temporary,'r:gz') as tar:
                recovered={m.name:hashlib.sha256(tar.extractfile(m).read()).hexdigest() for m in tar.getmembers() if m.isfile()}
            if recovered!=index:raise ValueError('Evidence archive verification failed')
            save(folder/'wire-evidence-index.json',index);temporary.replace(archive)
        # On a partial cleanup resume only delete files verified in the existing archive index.
        for p in files:
            if digest(p)!=index[str(p.relative_to(folder))]:raise ValueError('Evidence changed during archival')
            p.unlink()


def eval_job(root,cpath,output,policies,samplers,split,seeds,phase,env):
    output.mkdir(parents=True,exist_ok=True);plan=dict(policies=policies,samplers=samplers,split=split,seeds=seeds)
    locked=output/'plan.json'
    if locked.exists() and read(locked)!=plan:raise ValueError('Evaluation plan drift')
    save(locked,plan)
    if (output/'complete.json').exists():return True
    return run_child(root,[str(HERE/'evaluate.py'),'--config',str(cpath),'--output',str(output),'--plan',str(locked)],output,phase,env)


def supervise(root):
    root.mkdir(parents=True,exist_ok=True)
    with (root/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=read(HERE/'sweep-plan.json');env=dict(os.environ)
        env['TINKER_API_KEY']=(Path.home()/'.config/tinker/api-key').read_text().strip()
        meta=dict(plan_sha256=digest(HERE/'sweep-plan.json'),sources={str(p.relative_to(HERE)):digest(p) for p in sorted(HERE.glob('**/*.py'))},configs={str(p.relative_to(HERE)):digest(p) for p in sorted((HERE/'configs').glob('*.json'))},panel_sha256=digest(HERE/'panel/manifest.json'),split_sha256=digest(HERE/'panel/splits.json'))
        if (root/'experiment.json').exists() and read(root/'experiment.json')!=meta:raise ValueError('Sweep source/config drift')
        save(root/'experiment.json',meta);save(root/'queue.json',dict(plan=plan,status='running'))
        # Let the already-running validation-only diagnostic finish; never duplicate it.
        control=root/'allowance-control'
        while not (control/'comparison.json').exists():
            if (control/'interruption.json').exists():
                # A missing control does not block independent matched training baselines.
                break
            if not (control/'monitor.json').exists():break
            m=read(control/'monitor.json')
            if m.get('status') in ('failed','finished'):break
            if time.time()-m.get('updated_at',0)>180:break
            status(root,'waiting_for_existing_allowance_control',run_dir=str(control));time.sleep(15)
        # Reuse the already completed, verified plain 10% baseline.
        plain=read(HERE/'configs/10pct_low_lr.json')
        cached=root.parent/'rtg-sweep-20261204/screens/10pct_low_lr/evaluations/base-validation'
        cache={baseline_key(plain):(cached,plain)};ranking=[]
        for candidate in plan['candidates']:
            name=candidate['name'];cpath=HERE/candidate['config'];c=read(cpath);validate_config(c)
            run=root/'screens'/name;initialize(run,c,plan)
            if not (run/'evaluations/base-validation/summary.json').exists():
                source=None;srcconfig=None;key=baseline_key(c)
                if key in cache:source,srcconfig=cache[key]
                elif not c.get('strategy_hint') and c['assay_budget_percent']==10 and (control/'evaluations/base-validation/summary.json').exists():
                    source=control/'evaluations/base-validation'
                elif not c.get('strategy_hint') and c['assay_budget_percent']==5:
                    source=Path('/home/adityashah/cluster-results/local/medchem-rl/rtg-confirmation-20261203/validation/base')
                if source is not None:cache_baseline(run,c,plan,source,srcconfig)
            if shutil.disk_usage(root).free < 3*1024**3:raise RuntimeError('Less than 3 GiB local disk headroom; evidence preserved, new job not started')
            p=read(run/'progress.json')
            if p['status'] not in DONE:
                if not run_child(root,[str(Path(__file__)),'--worker','--config',str(cpath),'--output',str(run)],run,'screen:'+name,env):
                    ranking.append(dict(name=name,status='failed',run_dir=str(run)));save(root/'ranking.json',ranking);continue
            p=read(run/'progress.json')
            if p['status'] not in DONE:raise RuntimeError('Training stopped without finishing: '+name)
            base=read(run/'evaluations/base-validation/summary.json')['mean_elite_recall_percent'];best=p['best']
            ranking.append(dict(name=name,status='complete',run_dir=str(run),configuration=str(cpath),base_recall_percent=base,best_recall_percent=best['validation_recall_percent'],gain_pp=best['validation_recall_percent']-base,best=best,updates=p['updates'],groups=p['completed_groups']))
            cache[baseline_key(c)]=(run/'evaluations/base-validation',c);save(root/'ranking.json',ranking)
            from report import report
            report(root)
            status(root,'archiving_completed_screen',run_dir=str(run))
            compact_completed_screen(run)
        eligible=[r for r in ranking if r.get('gain_pp',0)>0]
        if not eligible:
            save(root/'decision.json',dict(status='no_positive_screen',recommendation='No full-pass promotion: inspect sparse rewards, protocol failures, gradient scale and prompt controls before new experiments. All screens retained.'))
            status(root,'complete_no_positive_screen');return
        winner=max(eligible,key=lambda r:r['gain_pp']);screen=Path(winner['run_dir']);dest=root/'promotion'/winner['name']
        save(root/'selected.json',winner)
        if not (dest/'configuration.json').exists():
            staging=dest.with_name(dest.name+'.preparing')
            if staging.exists():shutil.rmtree(staging)
            prepare_promotion(screen,staging,read(winner['configuration']),plan)
            staging.rename(dest)
        cpath=dest/'configuration.json'
        if read(dest/'progress.json')['status'] not in DONE:
            if not run_child(root,[str(Path(__file__)),'--worker','--config',str(cpath),'--output',str(dest)],dest,'full-pass:'+winner['name'],env):
                status(root,'failed_promotion',run_dir=str(dest));return
        p=read(dest/'progress.json');selected=p['best']['checkpoint'];samplers=read(dest/'sampler-paths.json')
        policies=dict(base=plan['initial_checkpoint'],selected=selected)
        native={k:samplers[k] for k in set(policies.values())}
        confirmation=root/'confirmation'
        if not eval_job(root,cpath,confirmation,policies,native,'validation',plan['confirmation_seeds'],'fresh_seed_confirmation',env):
            status(root,'failed_confirmation');return
        if not read(confirmation/'comparison.json')['confirmation_pass']:
            save(root/'decision.json',dict(status='confirmation_not_positive',selected=winner,rule='New holdout stays unused; no positive improvement claim.'))
            status(root,'complete_confirmation_not_positive');return
        if not eval_job(root,cpath,root/'new-holdout',policies,native,'test',plan['test_seeds'],'locked_new_holdout',env):
            status(root,'failed_holdout');return
        save(root/'decision.json',dict(status='complete',selected=winner,validation=read(confirmation/'comparison.json'),new_holdout=read(root/'new-holdout/comparison.json'),caveat='New holdout reserved from old training before new candidates. Original trained model saw it but none of these candidates did. One training seed; no claim of broad significance.'))
        status(root,'complete')


async def worker(output,config):
    from provider import Backend
    output.mkdir(parents=True,exist_ok=True)
    with (output/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            experiment=Experiment(output,HERE/'panel',read(config),Backend)
            await experiment.train()
        except BaseException as exc:
            save(output/'interruption.json',dict(type=type(exc).__name__,reason=str(exc),at=time.time()));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--worker',action='store_true');p.add_argument('--config',type=Path)
    a=p.parse_args()
    if a.worker:asyncio.run(worker(a.output,a.config))
    else:
        try:supervise(a.output)
        except BaseException as exc:
            save(a.output/'interruption.json',dict(type=type(exc).__name__,reason=str(exc),at=time.time()));raise
