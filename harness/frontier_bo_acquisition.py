"""Frozen development-grid selection and original-panel evaluation for BO v2."""
from __future__ import annotations
import argparse
import concurrent.futures
import csv
import fcntl
import json
import math
from pathlib import Path
import platform
import shutil
import time
import numpy as np
import scipy
import rdkit
from benchmark import digest, save
from frontier_bo import json_digest, check as check_v1
from frontier_benchmark import create_episode
from frontier_bo_acquisition_policy import MixturePolicy, CONFIGS, SETTINGS, VERSION
from run import load_manifest

HERE=Path(__file__).resolve().parent
DEPENDENCIES=['frontier_bo_acquisition.py','frontier_bo_acquisition_policy.py','frontier_bo_v2.py','frontier_bo_v2_policy.py','frontier_bo_v2_prepare.py',
              'frontier_bo.py','frontier_bo_policy.py','frontier_benchmark.py','frontier_protocol.py',
              'frontier_codex.py','benchmark.py','codex_client.py','menu.py','run.py','context.py',
              'tests/test_frontier_bo_acquisition.py','tests/test_frontier_bo_v2.py','tests/test_frontier_bo.py','tests/test_menu.py']


def compare_or_save(path,value,replay):
    from frontier_bo import diagnostics_equal
    if path.exists():
        previous=json.loads(path.read_text())
        if path.name.endswith('.decision.json'):
            left,right=dict(previous),dict(value);a=left.pop('diagnostics');b=right.pop('diagnostics')
            # Remove only new scores before using the original GP diagnostic checker.
            aa,bb=json.loads(json.dumps(a)),json.loads(json.dumps(b))
            for v in aa['candidates']+bb['candidates']:v.pop('acquisition_score',None)
            score_a=[v.get('acquisition_score') for v in a['candidates']]
            score_b=[v.get('acquisition_score') for v in b['candidates']]
            scores=all(x==y if x is None or y is None else math.isfinite(x) and math.isfinite(y) and math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-10) for x,y in zip(score_a,score_b))
            match=left==right and diagnostics_equal(aa,bb) and scores
        else:match=previous==value
        if not match:raise ValueError('Saved transaction differs from replay: '+str(path))
    elif replay:raise ValueError('Missing transaction: '+str(path))
    else:save(path,value)


def csv_write(path, rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def prepare(root):
    if root.exists(): raise ValueError('Use a new run directory')
    original=HERE/'frontier100-q75-triplicate-20261109'
    previous=HERE/'frontier100-bo-20261110'
    development=HERE/'frontier-bo-development-20261110'
    _,evaluation=check_v1(previous)
    dev=load_manifest(development/'manifest.private.json')
    if len(dev['environments'])!=24: raise ValueError('Expected 24 development environments')
    groups={r['provenance_group'] for r in evaluation['environments'].values()}
    if groups & {r['provenance_group'] for r in dev['environments'].values()}: raise ValueError('Group leakage')
    root.mkdir(parents=True)
    for phase,source in [('development',development),('evaluation',original)]:
        (root/phase).mkdir();shutil.copy2(source/'manifest.private.json',root/phase/'manifest.private.json')
    (root/'parents').mkdir()
    for dest,source in [('frontier-results.json',original/'results.json'),('frontier-episodes.csv',original/'per_episode.csv'),
                        ('bo-v1-results.json',previous/'results.json'),('bo-v1-episodes.csv',previous/'per_episode.csv')]:
        shutil.copy2(source,root/'parents'/dest)
    for name in DEPENDENCIES:
        destination=root/'source'/name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(HERE/name,destination)
    shutil.copy2(HERE.parent/'output/bo-acquisition-tests-20261110.txt',root/'policy-tests.txt')
    frozen=dict(version=VERSION,prepared_at_unix=time.time(),settings=SETTINGS,
        development_environments=24,evaluation_environments=100,repeats=3,budget=75,assay_cost=.01,
        development_configs=list(CONFIGS),expected_development_episodes=24*3*len(CONFIGS),
        selection_rule='highest development mean net reward; exact ties: fewer mean assays, then lexicographic config',
        evaluation_rule='freeze selected config plus same-family EI and binary with selected acquisition; all run, original primary remains gp-ei-cost',
        development_manifest_sha256=digest(root/'development/manifest.private.json'),
        evaluation_manifest_sha256=digest(root/'evaluation/manifest.private.json'),
        source_sha256={n:digest(HERE/n) for n in DEPENDENCIES},
        parent_sha256={p.name:digest(p) for p in sorted((root/'parents').iterdir())},
        tests_sha256=digest(root/'policy-tests.txt'),
        software=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,rdkit=rdkit.__version__),
        limitations=['Original 100 scores were inspected before development: a locked comparison, not a pristine unseen holdout.',
                    'Development is disjoint by conservative provenance group, not necessarily target or molecular structure.',
                    'Only 24 development groups; selection may overfit and its in-sample scores are optimistic.',
                    'STOP threshold is a calibrated heuristic, not a Bayes-optimal stopping solution.',
                    'No censored likelihood or multi-step neighbor-unlocking model; only current menu is scored.'])
    first=HERE/'frontier100-bo-v2-20261110'
    (root/'first-round').mkdir()
    for name in ('protocol.json','selection.json','development/per_episode.csv','development/replay-audit.json'):
        target=root/'first-round'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(first/name,target)
    frozen['first_round_evidence_sha256']={str(p.relative_to(root)):digest(p) for p in (root/'first-round').rglob('*') if p.is_file()}
    frozen['limitations'].append('Second adaptive development round on the same 24 groups after a first 12-setting sweep; selection optimism is not removed by three repeats.')
    save(root/'protocol.json',frozen)
    print(json.dumps(dict(status='prepared',development_episodes=frozen['expected_development_episodes'])),flush=True)


def check(root,phase,project=None):
    cfg=json.loads((root/'protocol.json').read_text())
    if cfg['settings']!=SETTINGS or cfg['version']!=VERSION: raise ValueError('Policy/settings changed')
    for name,sha in cfg['source_sha256'].items():
        if digest(HERE/name)!=sha: raise ValueError('Source changed: '+name)
    for name,sha in cfg['first_round_evidence_sha256'].items():
        if digest(root/name)!=sha: raise ValueError('First-round evidence changed')
    for name,sha in cfg['parent_sha256'].items():
        if digest(root/'parents'/name)!=sha: raise ValueError('Parent evidence changed')
    if digest(root/'policy-tests.txt')!=cfg['tests_sha256']: raise ValueError('Tests changed')
    path=root/phase/'manifest.private.json'
    if digest(path)!=cfg[f'{phase}_manifest_sha256']: raise ValueError('Manifest changed')
    if project:
        from frontier_replay_portable import relocated_manifest
        manifest=relocated_manifest(path,project)
    else: manifest=load_manifest(path)
    if phase=='development': arms=cfg['development_configs']
    else:
        selection=json.loads((root/'selection.json').read_text())
        if selection['protocol_sha256']!=digest(root/'protocol.json'): raise ValueError('Selection protocol changed')
        if selection['development_episodes_sha256']!=digest(root/'development/per_episode.csv'): raise ValueError('Selection data changed')
        arms=selection['evaluation_configs']
    return cfg,manifest,arms


def episode(root,row,config,replicate,pool,replay=False):
    from frontier_protocol import StopEpisode
    from menu import MenuEpisode
    path=root/'runs'/config/f'replicate-{replicate}'/row['environment_id']
    if not replay: path.mkdir(parents=True,exist_ok=True)
    env=StopEpisode(MenuEpisode(pool,seed=row['seed'],start_id=row['start_id'],id_key=row['id_key'],
                               budget=75,menu_size=8,task_context=row['task_context']))
    seed=f'bo-ties:20261110:{row["environment_id"]}:{replicate}'
    policy=MixturePolicy(config,seed);actions=[]
    while not env.observation()['terminated']:
        obs=env.observation();index=len(actions);choice=policy.choose(obs)
        if len(choice['rationale'].split())>60 or len(choice['rationale'])>600: raise ValueError('Rationale limit')
        compare_or_save(path/f'step-{index:03d}.decision.json',dict(decision=index+1,observation=obs,**choice),replay)
        transition=env.step({'action':choice['action']});after=transition.pop('observation')
        transition['post_observation_sha256']=json_digest(after)
        compare_or_save(path/f'step-{index:03d}.transition.json',transition,replay)
        actions.append(choice['action'])
    m=env.evaluation()
    result=dict(arm=config,replicate=replicate,environment=row['environment_id'],group=row['provenance_group'],
                seed=seed,actions=actions,metrics=m)
    compare_or_save(path/'evaluation.private.json',result,replay)
    if len(list(path.glob('step-*.decision.json')))!=len(actions) or len(list(path.glob('step-*.transition.json')))!=len(actions):
        raise ValueError('Extra transactions')
    record=dict(arm=config,replicate=replicate,environment=row['environment_id'],group=row['provenance_group'],
                net_reward=m['net_reward'],gain=m['improvement'],queries_used=m['query_count'],
                stopped=int(m['stopped_by_model']),model_failed=0,decisions=len(actions))
    return record


def environment_job(task):
    root,row,arms,replay=task
    pool=create_episode(row).pool
    return [episode(Path(root),row,arm,rep,pool,replay) for arm in arms for rep in (1,2,3)]


def run(root,phase,workers=4,replay=False,project=None):
    cfg,manifest,arms=check(root,phase,project)
    with (root/f'{phase}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tasks=[(str(root/phase),r,arms,replay) for r in manifest['environments'].values()]
        records=[];started=time.time()
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(environment_job,task) for task in tasks]
            for future in concurrent.futures.as_completed(futures):
                records+=future.result()
                progress=dict(phase=phase,replay=replay,completed=len(records),expected=len(tasks)*len(arms)*3,
                              elapsed_seconds=time.time()-started)
                save(root/f'{phase}-progress.json',progress);print(json.dumps(progress),flush=True)
        records.sort(key=lambda r:(r['arm'],r['environment'],r['replicate']))
        output=root/phase/'per_episode.csv'
        if replay:
            with output.open() as f: original=list(csv.DictReader(f))
            if [{k:str(v) for k,v in r.items()} for r in records]!=original: raise ValueError('Replay CSV mismatch')
            save(root/phase/'replay-audit.json',dict(status='PASS',episodes=len(records),decisions=sum(r['decisions'] for r in records),
                 comparison='Observations/actions/rationales/rewards exact; derived GP floats abs/rel 1e-10',
                 per_episode_sha256=digest(output)))
        else: csv_write(output,records)
    return records


def select(root):
    if (root/'selection.json').exists(): raise ValueError('Selection already frozen')
    cfg,manifest,arms=check(root,'development')
    if json.loads((root/'development/replay-audit.json').read_text())['status']!='PASS': raise ValueError('Replay first')
    with (root/'development/per_episode.csv').open() as f: rows=list(csv.DictReader(f))
    names=list(manifest['environments']);summaries={}; matrices={}
    for arm in arms:
        entries={(int(r['replicate']),r['environment']):r for r in rows if r['arm']==arm}
        if set(entries)!={(rep,n) for rep in (1,2,3) for n in names}: raise ValueError('Missing development episode')
        matrix=np.array([[float(entries[rep,n]['net_reward']) for n in names] for rep in (1,2,3)])
        matrices[arm]=matrix.mean(axis=0)
        summaries[arm]=dict(mean_reward=float(matrix.mean()),repeat_means=matrix.mean(axis=1).tolist(),
            mean_assays=float(np.mean([float(r['queries_used']) for r in entries.values()])))
    order=sorted(arms,key=lambda a:(-summaries[a]['mean_reward'],summaries[a]['mean_assays'],a));winner=order[0]
    p=CONFIGS[winner];counter={a:0 for a in arms}
    for i in range(len(names)):
        chosen=min(arms,key=lambda a:(-float(np.delete(matrices[a],i).mean()),summaries[a]['mean_assays'],a));counter[chosen]+=1
    evaluation_configs=sorted({winner,f'{p["family"]}-ei',f'binary-{p["acquisition"]}'})
    if not evaluation_configs: evaluation_configs=[winner]
    save(root/'selection.json',dict(status='frozen_before_evaluation',selected_config=winner,
        evaluation_configs=evaluation_configs,ranking=order,summaries=summaries,
        leave_one_group_out_selection_counts=counter,protocol_sha256=digest(root/'protocol.json'),
        development_episodes_sha256=digest(root/'development/per_episode.csv'),selected_at_unix=time.time(),
        interpretation='All development scores are model-selection results, not unbiased evaluation estimates.'))
    print(json.dumps(dict(selected_config=winner,summary=summaries[winner],evaluation_configs=evaluation_configs)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','run','replay','select'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--phase',choices=['development','evaluation'])
    p.add_argument('--workers',type=int,default=4);p.add_argument('--project',type=Path);a=p.parse_args()
    if not 1<=a.workers<=4: raise ValueError('Use 1–4 workers')
    if a.command=='prepare': prepare(a.root.resolve())
    elif a.command=='select': select(a.root.resolve())
    else: run(a.root.resolve(),a.phase,a.workers,a.command=='replay',a.project)
