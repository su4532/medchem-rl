"""Resumable 12-environment x 3-repeat Astra/Luna/random recovery pilot."""
from __future__ import annotations
import argparse
import ast
import asyncio
from collections import Counter
import fcntl
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import statistics
import time
from benchmark import digest,save
import gap95_codex as codex
from gap95_protocol import (VERSION,GapEpisode,InvalidToolCall,public,render_input,
    branch_decision,selection_decision)

HERE=Path(__file__).resolve().parent


def immutable(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if json.loads(path.read_text())!=value:raise RuntimeError('Replay mismatch: '+str(path))
    else:save(path,value)


def sources():
    pending=[HERE/x for x in ('gap95_run.py','gap95_protocol.py','gap95_codex.py','gap95_sdk.py',
                             'gap95_cache.py','gap95_prepare.py','gap95_preflight.py','isolated_codex.py')]
    visited=set()
    while pending:
        path=pending.pop().resolve()
        if path in visited:continue
        visited.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names=([x.name for x in node.names] if isinstance(node,ast.Import) else
                   [node.module] if isinstance(node,ast.ImportFrom) and node.module else [])
            for name in names:
                p=HERE/(name.split('.')[0]+'.py')
                if p.exists():pending.append(p)
    visited.update((HERE.parent/'pilot/medchem_env').glob('*.py'))
    return {str(p):digest(p) for p in sorted(visited)}


def history_row(branch,selected):
    return dict(compound_id=selected['compound_id'],branch_compound_id=branch['branch_compound_id'],
        exact_jumps=branch['exact_jumps'],branch_rationale=branch['rationale'],selection_rationale=selected['rationale'])


async def decision(root,ep,history,model,cycle,stage,branch=None):
    feedback=[];usages=[]
    for attempt in range(3):
        folder=root/f'cycle-{cycle:03d}'/stage/f'attempt-{attempt+1}'
        value=public(ep,history,branch,feedback or None)
        immutable(folder/'input.json',value)
        text=render_input(value)
        p=folder/'input.txt'
        if p.exists() and p.read_text()!=text:raise RuntimeError('Prompt replay mismatch')
        if not p.exists():p.write_text(text)
        response=await codex.call(root.parents[3]/'runtime',folder,value,model,effort='high')
        usages.append(dict(cycle=cycle,stage=stage,attempt=attempt+1,**response['token_usage']['last']))
        try:
            result=branch_decision(response['calls'],ep) if stage=='branch' else selection_decision(response['calls'],ep,branch)
            immutable(folder/'decision.json',result)
            return result,usages
        except (InvalidToolCall,json.JSONDecodeError) as exc:
            error=dict(error_type=type(exc).__name__,message=str(exc),rejected_calls=response['calls'],
                       remaining_corrections=2-attempt)
            immutable(folder/'rejection.json',error)
            feedback.append(error)
    return None,usages


async def model_episode(run,row,model,rep):
    folder=run/'episodes'/model/f'repeat-{rep}'/row['environment_id']
    folder.mkdir(parents=True,exist_ok=True)
    ep=GapEpisode(row);history=[];usages=[];failure=None
    while ep.termination_reason is None:
        cycle=ep.engine.query_count
        branch,u=await decision(folder,ep,history,model,cycle,'branch');usages+=u
        if branch is None:failure='invalid_branch_after_three_attempts';break
        if branch['tool']=='stop':
            ep.stop();immutable(folder/f'cycle-{cycle:03d}'/'stop.json',dict(decision=branch));break
        selected,u=await decision(folder,ep,history,model,cycle,'selection',branch);usages+=u
        if selected is None:failure='invalid_selection_after_three_attempts';break
        trans=ep.assay(branch['branch_compound_id'],branch['exact_jumps'],selected['compound_id'])
        immutable(folder/f'cycle-{cycle:03d}'/'transition.private.json',dict(branch=branch,selected=selected,transition=trans))
        history.append(history_row(branch,selected))
        save(folder/'progress.json',dict(assays=ep.engine.query_count,budget=ep.engine.budget))
    result=dict(status='protocol_failure' if failure else 'complete',failure=failure,
        environment_id=row['environment_id'],model=model,repeat=rep,stratum=row['stratum'],
        metrics=ep.metrics(),history=history,usages=usages)
    # Recovery is the user's endpoint. A later protocol failure does not undo
    # an already recovered hit; report compliant completion separately.
    result['pass']=result['metrics']['pass_at_5pct']
    result['compliant_pass']=not failure and result['pass']
    immutable(folder/'evaluation.private.json',result)
    return result


def random_episode(run,row,rep):
    folder=run/'episodes'/'random'/f'repeat-{rep}'/row['environment_id']
    seed=int(hashlib.sha256(f'gap95-random:{rep}:{row["environment_id"]}'.encode()).hexdigest()[:16],16)
    rng=random.Random(seed);ep=GapEpisode(row,unrestricted=True);history=[]
    while not ep.metrics()['success'] and ep.termination_reason is None:
        pairs=[(option['compound_id'],d) for option in ep.branch_options() for d in option['available_exact_jumps']]
        b,d=rng.choice(pairs);node=rng.choice(ep.candidates(b,d));cid=ep.node_to_id[node]
        ep.assay(b,d,cid)
        history.append(dict(compound_id=cid,branch_compound_id=b,exact_jumps=d,
                            branch_rationale='Uniform legal pair.',selection_rationale='Uniform endpoint.'))
    result=dict(status='complete',model='random',repeat=rep,environment_id=row['environment_id'],
        stratum=row['stratum'],seed=seed,metrics=ep.metrics(),history=history,usages=[])
    result['pass']=result['metrics']['pass_at_5pct']
    result['end_reason']='evaluator_first_hit' if result['metrics']['success'] else ep.termination_reason
    immutable(folder/'evaluation.private.json',result)
    return result


def verify(run):
    rows=json.loads((run/'pilot-manifest.private.json').read_text())['environments'];count=0
    for path in sorted((run/'episodes').glob('*/*/*/evaluation.private.json')):
        result=json.loads(path.read_text());row=rows[result['environment_id']]
        ep=GapEpisode(row,unrestricted=result['model']=='random')
        for h in result['history']:
            ep.assay(h['branch_compound_id'],h['exact_jumps'],h['compound_id'])
        if result['metrics']['termination_reason']=='model_stop':ep.stop()
        assert ep.metrics()==result['metrics'],path
        assert result['pass']==ep.metrics()['pass_at_5pct']
        assert len(ep.measured)==len(set(ep.measured))
        if result['model']!='random':assert ep.engine.query_count<=row['additional_budget']
        count+=1
    save(run/'verification.json',dict(status='PASS',episodes_replayed=count,expected=108,
         checks=['all chosen endpoints obey committed graph distance','no repeat assays','metrics and first hits replay',
                 'model budgets respected','protocol failures distinguished']))
    return count


def report(run):
    rows=json.loads((run/'pilot-manifest.private.json').read_text())['environments']
    results=[json.loads(p.read_text()) for p in sorted((run/'episodes').glob('*/*/*/evaluation.private.json'))]
    summary=[]
    for model in ('gpt-6-astra','gpt-6-luna','random'):
        for stratum in ('all','gap95','random'):
            selected=[r for r in results if r['model']==model and (stratum=='all' or r['stratum']==stratum)]
            expected=(12 if stratum=='all' else 10 if stratum=='gap95' else 2)*3
            usages=[u for r in selected for u in r['usages']]
            input_tokens=sum(u.get('inputTokens',0) for u in usages);cache=sum(u.get('cachedInputTokens',0) for u in usages)
            record=dict(model=model,stratum=stratum,completed=len(selected),expected=expected,
                passes=sum(r['pass'] for r in selected),pass_rate=None if not selected else sum(r['pass'] for r in selected)/len(selected),
                protocol_failures=sum(r['status']=='protocol_failure' for r in selected),
                compliant_passes=sum(r['pass'] and r['status']=='complete' for r in selected),
                starting_successes=sum(r['metrics']['starting_success'] for r in selected),
                mean_assays=None if not selected else statistics.mean(r['metrics']['additional_assays'] for r in selected),
                cache_input_fraction=cache/input_tokens if input_tokens else None,input_tokens=input_tokens,cached_input_tokens=cache,
                repeats={str(rep):dict(passes=sum(r['pass'] for r in selected if r['repeat']==rep),
                                      completed=sum(r['repeat']==rep for r in selected)) for rep in (1,2,3)})
            if model=='random' and selected:
                hits=[r['metrics']['first_hit_additional_assays'] for r in selected if r['metrics']['success']]
                record.update(eventual_success=sum(r['metrics']['success'] for r in selected)/len(selected),
                    first_hit_assays_median=statistics.median(hits) if hits else None,
                    first_hit_assays_mean=statistics.mean(hits) if hits else None,
                    first_hit_assays_range=[min(hits),max(hits)] if hits else None,
                    mean_fraction_to_hit=statistics.mean(r['metrics']['first_hit_fraction'] for r in selected if r['metrics']['success']))
            summary.append(record)
    value=dict(status='complete' if len(results)==108 else 'incomplete',completed=len(results),expected=108,summary=summary,
        model_episodes_expected=72,random_episodes_expected=36,
        qualification='Exact-label recovery; three repeats per fixed environment are clustered, not 36 independent environments. Random eventual success uses no assay cap.')
    save(run/'summary.json',value)
    return value


def freeze(run):
    audit=json.loads((run/'offline-audit/audit.json').read_text())
    cache=json.loads((run/'live-cache/cache-audit.json').read_text())
    now=sources()
    if audit['status']!='PASS' or audit['source_files']!=now:raise RuntimeError('Audit source mismatch')
    if cache['status']!='PASS' or cache['source_files']!=now:raise RuntimeError('Caching not verified on current source')
    config=dict(version=VERSION,source_files=now,manifest_sha256=digest(run/'pilot-manifest.private.json'),
        offline_audit_sha256=digest(run/'offline-audit/audit.json'),cache_audit_sha256=digest(run/'live-cache/cache-audit.json'),
        sdk_executable_sha256=digest(codex.sdk.base.sdk.executable()),models=['gpt-6-astra','gpt-6-luna'],
        sdk_version=importlib.metadata.version('openai-codex'),
        runtime_files={str(p.relative_to(run)):digest(p) for p in sorted((run/'runtime').rglob('*')) if p.is_file()},
        effort='high',repeats=3,expected_episodes=108,concurrency=8)
    immutable(run/'configuration.json',config)
    for p in now:
        dest=run/'source'/Path(p).relative_to(HERE.parent);dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():dest.write_bytes(Path(p).read_bytes())
        assert digest(dest)==now[p]


async def launch(run):
    codex.require_isolation();freeze(run)
    lock=(run/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=json.loads((run/'pilot-manifest.private.json').read_text())['environments']
    for row in rows.values():
        for rep in (1,2,3):random_episode(run,row,rep)
    report(run)
    queue=asyncio.Queue();hold=asyncio.Event()
    for rep in (1,2,3):
        for row in rows.values():
            for model in ('gpt-6-astra','gpt-6-luna'):queue.put_nowait((row,model,rep))
    async def worker():
        while not queue.empty() and not hold.is_set():
            row,model,rep=queue.get_nowait()
            folder=run/'episodes'/model/f'repeat-{rep}'/row['environment_id']
            if (folder/'evaluation.private.json').exists():continue
            try:
                r=await model_episode(run,row,model,rep)
                print(json.dumps(dict(model=model,repeat=rep,environment=row['environment_id'],passed=r['pass'],assays=r['metrics']['additional_assays'])),flush=True)
            except Exception as e:
                hold.set();folder.mkdir(parents=True,exist_ok=True)
                save(folder/'infrastructure-interruption.json',dict(error_type=type(e).__name__,message=str(e),time=time.time()))
                print('INFRASTRUCTURE HOLD',type(e).__name__,str(e),flush=True)
            report(run)
    await asyncio.gather(*(worker() for _ in range(8)))
    verify(run);value=report(run);print(json.dumps(dict(status=value['status'],completed=value['completed'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','report','verify']);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.output.resolve()
    if a.action=='run':asyncio.run(launch(root))
    elif a.action=='verify':print(verify(root))
    else:print(json.dumps(report(root),indent=2))
