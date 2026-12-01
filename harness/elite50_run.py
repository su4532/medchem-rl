"""Prospective 40-target extension; unchanged elite8 observations and decisions.

Original ten-target evidence is read-only. All new calls use isolated official
SDK threads and the already validated GPT / corrected Qwen128 transports.
"""
from __future__ import annotations
import argparse
import ast
import asyncio
from collections import defaultdict, deque
import copy
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import time

from benchmark import digest, save
import elite8_run as base
import elite8_codex as gpt
import elite8_codex_qwen128 as qwen
from elite8_transport_continue import Adapter as GPTAdapter
from elite8_qwen128_limit import inspect_limit
from elite8_preflight import qwen_mock
from gap95_preflight import contract_checks, mock_response, next_pair
from gap95_protocol import GapEpisode, public, render_input, branch_decision, selection_decision
from gap95_run import immutable, history_row

HERE = Path(__file__).resolve().parent
OLD = HERE / 'elite8-comparison-qwen128-20261126'
QOLD = HERE / 'elite8-qwen128-20261126'
PANEL = HERE / 'gap95-panel-20261122/manifest.private.json'
VERSION = 'elite50-prospective40-v1'
SEED = 2026112601
ARMS = base.ARMS
ALIASES = {
    'Cyclin-T1/Cyclin-dependent kinase 9': 'Cyclin-dependent kinase 9',
    'Isocitrate dehydrogenase [NADP] cytoplasmic [R132H]': 'Isocitrate dehydrogenase [NADP] cytoplasmic',
    'Proto-oncogene tyrosine-protein kinase receptor Ret (aa658-end)': 'Proto-oncogene tyrosine-protein kinase receptor Ret',
    'Serine/threonine-protein kinase pim-1': 'Serine/threonine-protein kinase PIM',
    'VIM-1 protein': 'VIM-1 metallo-beta-lactamase',
}
# Ambiguous viral labels cannot establish unique biological targets here.
# Galectin-1 was already used in a live transport fixture, not a scored target.
EXCLUDED = {'Genome polyprotein', 'Nucleoprotein', 'Polymerase basic protein 2',
            'Replicase polyprotein 1ab', 'Galectin-1'}


def load(path):
    return json.loads(Path(path).read_text())


def rank(value):
    return hashlib.sha256(f'{SEED}:{value}'.encode()).hexdigest()


def sources():
    pending = [Path(__file__), HERE/'isolated_codex.py', HERE/'elite8_template_check.py']
    visited = set()
    while pending:
        p = pending.pop().resolve()
        if p in visited: continue
        visited.add(p)
        for node in ast.walk(ast.parse(p.read_text())):
            names = ([x.name for x in node.names] if isinstance(node, ast.Import) else
                     [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in names:
                candidate = HERE/(name.split('.')[0]+'.py')
                if candidate.exists(): pending.append(candidate)
    visited.update((HERE.parent/'pilot/medchem_env').glob('*.py'))
    visited.update((HERE/'pocket_explorer').glob('*.py'))
    return {str(p): digest(p) for p in sorted(visited)}


def graph(row):
    assert digest(row['path']) == row['sha256']
    raw = load(row['path'])
    nodes = {n['id']: n for n in raw['nodes']}
    adj = {n: set() for n in nodes}
    for e in raw['edges']:
        adj[e['source']].add(e['target']); adj[e['target']].add(e['source'])
    vals = {n:x['measurement']['p_activity'] for n,x in nodes.items()
            if x['measurement'].get('p_activity') is not None}
    assert max(vals.values()) == row['best_exact_pactivity']
    elite = {n for n,v in vals.items() if v >= max(vals.values())-math.log10(3)-1e-10}
    return nodes, adj, elite


def feasibility(row):
    nodes, adj, elite = graph(row)
    dist = {row['start_id']:0}; parent = {}; queue = deque(dist)
    while queue:
        node = queue.popleft()
        for other in sorted(adj[node]):
            if other not in dist:
                dist[other] = dist[node]+1; parent[other] = node; queue.append(other)
    costs = {n: math.ceil(dist[n]/3) if n in dist else None for n in sorted(elite)}
    reachable = [n for n in elite if costs[n] is not None and costs[n] <= row['additional_budget']]
    if not reachable:
        return dict(target=row['target'],feasible=False,minimum_additional_assays=None,
            additional_budget=row['additional_budget'],elite_count=len(elite),
            all_elite_individually_feasible=False,elite_minimum_assays=costs,private_oracle_witness=[])
    best = min(reachable, key=lambda n:(costs[n],n))
    path = [best]
    while path[-1] != row['start_id']: path.append(parent[path[-1]])
    path.reverse()
    ep = GapEpisode(row); witness = []
    for i in range(0,len(path)-1,3):
        end = min(i+3,len(path)-1)
        b, c = ep.node_to_id[path[i]], ep.node_to_id[path[end]]
        ep.assay(b,end-i,c); witness.append(dict(branch=b,jumps=end-i,compound=c))
    assert ep.metrics()['pass_at_5pct'] and ep.engine.query_count == costs[best]
    return dict(target=row['target'], feasible=True, minimum_additional_assays=costs[best],
        additional_budget=row['additional_budget'], elite_count=len(elite),
        all_elite_individually_feasible=len(reachable)==len(elite),
        elite_minimum_assays=costs, private_oracle_witness=witness)


def prepare(root):
    root.mkdir(parents=True,exist_ok=True)
    old = load(OLD/'manifest.private.json'); panel = load(PANEL)
    old_groups = {ALIASES.get(r['target'],r['target']) for r in old['environments'].values()}
    groups = defaultdict(list)
    for row in panel['environments'].values():
        group = ALIASES.get(row['target'],row['target'])
        if (row['stratum']=='gap95' and row['gap95_certified_strict'] and row['optimum_resolved']
            and row['start_available'] and row['additional_budget']>=1
            and group not in old_groups and row['target'] not in EXCLUDED):
            groups[group].append(row)
    screens={r['environment_id']:feasibility(r) for values in groups.values() for r in values}
    feasible_groups={g:[r for r in values if screens[r['environment_id']]['feasible']] for g,values in groups.items()}
    feasible_groups={g:v for g,v in feasible_groups.items() if v}
    selected_groups = sorted(feasible_groups,key=rank)[:40]
    rows = {r['environment_id']:r for group in selected_groups
            for r in [min(feasible_groups[group],key=lambda r:rank(r['environment_id']))]}
    assert len(rows)==40 and len({r['provenance_group'] for r in rows.values()})==40
    assert not set(rows) & set(old['environments'])
    manifest = {k:copy.deepcopy(v) for k,v in old.items()
                if k in ('elite_rule','gap_rule','budget_rule','start_policy','reward','history','action_space')}
    manifest.update(version=VERSION,selection_seed=SEED,source_manifest=str(PANEL),source_manifest_sha256=digest(PANEL),
        original10_manifest=str(OLD/'manifest.private.json'),original10_manifest_sha256=digest(OLD/'manifest.private.json'),
        selection='Filter budget-infeasible environments; SHA256 seeded ordering of canonical target groups, then seeded one-environment selection per group; no model outcomes used.',
        aliases=ALIASES,excluded_targets=sorted(EXCLUDED),eligible_target_groups=len(groups),
        feasible_target_groups=len(feasible_groups),selected_target_groups=selected_groups,environments=rows,arms=[dict(arm=a,model=m,effort='native thinking' if a=='qwen-native' else e) for a,m,e in ARMS],
        repeats=8,expected_episodes=1280,combined_targets=50,
        primary_analysis='40 additional targets; original10 and combined50 reported separately.',
        pass_at_8='Mean target indicator of at least one elite recovery in eight independent rollouts.',
        output_limit_policy='A complete provider output-limit finish ends the rollout; score elite recovery in already committed assays. No hit is failure, prior hit remains success. Incomplete/network streams remain interruptions.',
        qwen_output_token_limit=131072,
        uncertainty='95% target-level percentile bootstrap, 10000 resamples, paired target resampling for model differences; seed 2026112601.',
        random_baseline='2048 independent rollouts per target; uniform legal (measured branch, exact distance) pair, then uniform unmeasured endpoint; full assay cap; no voluntary STOP; pass@8 over 256 disjoint groups. Early calculation exit after elite hit affects only pass, never reported assay cost.')
    immutable(root/'manifest.private.json',manifest)
    immutable(root/'selection-feasibility-screen.private.json',screens)
    proofs={eid:screens[eid] for eid in rows}
    immutable(root/'budget-feasibility.private.json',dict(status='PASS',private_oracle_only=True,
        scored_model_calls=0,all_targets_feasible=True,rows=proofs))
    if not (root/'runtime/settings.json').exists():
        shutil.copytree(QOLD/'runtime',root/'runtime')
        path=root/'runtime/settings.json'; settings=load(path)
        settings={k:v.replace(str(QOLD/'runtime'),str(root/'runtime')) if isinstance(v,str) else v for k,v in settings.items()}
        save(path,settings)
    for name in ('official-chat-template.jinja','template-source.json','official-tokenizer.json'):
        source=QOLD/name
        if source.exists():
            if not (root/name).exists():shutil.copy2(source,root/name)
            assert digest(root/name)==digest(source)
    for eid,row in rows.items():immutable(root/'previews'/(eid+'.json'),public(GapEpisode(row),[]))
    return manifest


class Adapter:
    def __init__(self,root):self.gpt=GPTAdapter(root)
    async def call(self,runtime,directory,value,model,*args,**kwargs):
        transport=qwen if model==qwen.qwen.MODEL else self.gpt
        return await transport.call(runtime,directory,value,model,*args,**kwargs)


def template_check(root,directory,live=False):
    # Isolated helper process: tokenizer/Jinja are installed in this interpreter.
    script = '''import json,sys
from pathlib import Path
from tokenizers import Tokenizer
sys.path.insert(0,sys.argv[1])
from elite8_template_check import render
root,d=map(Path,sys.argv[2:4]);wire=json.loads((d/'qwen-wire-request.json').read_text())
text=render((root/'official-chat-template.jinja').read_text(),wire)
assert [m['role'] for m in wire['messages']]==['system','user']
assert all(m['content'] in text for m in wire['messages'])
out={'status':'PASS','full_public_text':True}
if sys.argv[4]=='live':
 tokenizer=Tokenizer.from_file(str(root/'official-tokenizer.json'))
 count=len(tokenizer.encode(text,add_special_tokens=False).ids)
 actual=json.loads((d/'qwen-response.json').read_text())['usage']['prompt_tokens']
 assert abs(count-actual)<=32,(count,actual)
 out.update(expected_input_tokens=count,reported_input_tokens=actual)
print(json.dumps(out))'''
    result=subprocess.run(['/opt/anaconda3/bin/python3','-c',script,str(HERE),str(root),str(directory),'live' if live else 'mock'],check=True,capture_output=True,text=True)
    return json.loads(result.stdout)


async def cap_contract_checks(root):
    """Synthetic complete caps before/after an elite; never calls a provider."""
    fixture=next(r for eid,r in load(root/'manifest.private.json')['environments'].items()
                 if r['additional_budget']>=2 and load(root/'budget-feasibility.private.json')['rows'][eid]['minimum_additional_assays']==1)
    testroot=root/'offline-cap-tests';testroot.mkdir(exist_ok=True)
    immutable(testroot/'manifest.private.json',dict(environments={fixture['environment_id']:fixture}))
    if not (testroot/'runtime').exists():(testroot/'runtime').symlink_to(root/'runtime',target_is_directory=True)
    def mock_cap(wire):
        return 'data: '+json.dumps(dict(model=qwen.qwen.MODEL,choices=[dict(index=0,delta=dict(role='assistant'),finish_reason='length')],
            usage=dict(prompt_tokens=2000,completion_tokens=131072,total_tokens=133072)))+'\n\ndata: [DONE]\n\n'
    class MockCap:
        async def call(self,runtime,directory,value,model,**kwargs):
            return await qwen.call(runtime,directory,value,model,timeout=60,_mock=mock_cap,**kwargs)
    previous=base.codex;base.codex=MockCap();records=[]
    try:
        for prior_hit in (False,True):
            ep=GapEpisode(fixture);history=[]
            folder=testroot/'episodes'/'qwen-native'/f'repeat-{1+int(prior_hit)}'/fixture['environment_id']
            if prior_hit:
                w=load(root/'budget-feasibility.private.json')['rows'][fixture['environment_id']]['private_oracle_witness'][0]
                b=dict(tool='branch',branch_compound_id=w['branch'],exact_jumps=w['jumps'],rationale='Private offline oracle test.')
                s=dict(tool='assay',compound_id=w['compound'],rationale='Private offline oracle test.')
                t=ep.assay(w['branch'],w['jumps'],w['compound']);history.append(history_row(b,s))
                immutable(folder/'cycle-000/transition.private.json',dict(branch=b,selected=s,transition=t))
            try:await base.decision(testroot,folder,ep,history,ARMS[2],ep.engine.query_count,'branch')
            except Exception:pass
            else:raise AssertionError('Length finish passed as valid decision')
            result,evidence=inspect_limit(testroot,folder)
            assert result['pass']==prior_hit and result['terminal_cause']=='output_token_limit'
            immutable(folder/'test-result.json',dict(result=result,evidence=evidence))
            records.append(dict(prior_hit=prior_hit,scored_pass=result['pass'],extra_inference_calls=0))
            failed=Path(evidence['failed_stage']);raw=(failed/'qwen-upstream.sse').read_text()
            # Remove only the terminal marker in a separate negative fixture.
            negative=folder.with_name(folder.name+'-incomplete');shutil.copytree(folder,negative)
            manifest=load(testroot/'manifest.private.json');manifest['environments'][negative.name]=fixture
            save(testroot/'manifest.private.json',manifest)
            incomplete=negative/failed.relative_to(folder)/'qwen-upstream.sse'
            incomplete.write_text(raw.replace('data: [DONE]\n\n',''))
            try:inspect_limit(testroot,negative)
            except ValueError:pass
            else:raise AssertionError('Incomplete stream was scored')
    finally:base.codex=previous
    return records


async def audit(root,live=False):
    gpt.require_isolation();manifest=prepare(root);hashes=sources()
    out=root/('live-audit' if live else 'offline-audit')
    assert not (out/'audit.json').exists()
    checks=[] if live else contract_checks(load(PANEL),load(HERE/'gap95-panel-20261122/pilot-manifest.private.json'))
    # Reuse an already seen unscored fixture; don't spend scored-panel decisions.
    row=next(r for r in load(PANEL)['environments'].values() if r['target']=='Galectin-1')
    records=[]
    arms=[ARMS[2]] if live else ARMS
    for arm,model,effort in arms:
        ep=GapEpisode(row);history=[]
        for step in range(1 if live else 2):
            branch=next_pair(ep)
            for stage in ('branch','selection'):
                value=public(ep,history,None if stage=='branch' else branch)
                d=out/f'{arm}-{stage}-{step}';transport=qwen if arm=='qwen-native' else gpt
                mock=None if live else qwen_mock if arm=='qwen-native' else mock_response
                response=await transport.call(root/'runtime',d,value,model,effort=effort,_mock=mock,timeout=7250 if live else 60)
                wire=load(d/'upstream-wire-request.json');original=load(d/'sdk-wire-request.json')
                assert wire==transport.transform(original,value,model,effort)
                assert not wire.get('previous_response_id')
                assert all(x not in json.dumps(wire) for x in ('AGENTS.md','HIDDEN_QWEN_MUST_NOT_REPLAY','OFFLINE_HIDDEN_MUST_NOT_REAPPEAR'))
                if arm=='qwen-native':
                    chat=load(d/'qwen-wire-request.json')
                    assert chat==qwen.qwen.payload(wire) and chat['max_tokens']==131072
                    assert chat['messages'][1]['content']==render_input(value)
                    checked=template_check(root,d,live)
                else:checked={'status':'PASS','effort':original['reasoning']['effort']}
                replay=await transport.call(root/'runtime',d,value,model,effort=effort,_mock=mock)
                assert replay==response
                if stage=='branch':
                    decision=branch_decision(response['calls'],ep)
                    if decision['tool']=='branch':branch=decision
                else:
                    decision=selection_decision(response['calls'],ep,branch)
                    ep.assay(branch['branch_compound_id'],branch['exact_jumps'],decision['compound_id'])
                    history.append(history_row(branch,decision))
                records.append(dict(arm=arm,step=step,stage=stage,thread_id=response['thread_id'],validation=checked))
                print(json.dumps(records[-1]),flush=True)
    assert len({r['thread_id'] for r in records})==len(records)
    if not live:
        sample=public(GapEpisode(row),[]); original=load(out/'astra-low-branch-0/sdk-wire-request.json')
        for case in ('reasoning','developer','tools','model','effort','continuation'):
            bad=copy.deepcopy(original)
            if case=='reasoning':bad['input'].append(dict(type='reasoning',encrypted_content='PRIVATE'))
            elif case=='developer':next(x for x in bad['input'] if x.get('type')=='message' and x.get('role')=='developer')['content'][0]['text']+=' AGENTS'
            elif case=='tools':bad['tools']=[dict(name='shell')]
            elif case=='model':bad['model']='wrong'
            elif case=='effort':bad['reasoning']['effort']='high'
            else:bad['previous_response_id']='previous'
            try:gpt.transform(bad,sample,'gpt-6-astra','low')
            except ValueError:pass
            else:raise AssertionError(case)
        rows=manifest['environments'];fake=[dict(arm=a,environment_id=eid,repeat=rep,**{'pass':i==0 and rep==8},
            status='complete',metrics={'termination_reason':'budget_exhausted'},usages=[])
            for a,_,_ in ARMS for i,eid in enumerate(rows) for rep in range(1,9)]
        full=summarize(rows,fake);partial=summarize(rows,fake[:-1])
        assert full['status']=='complete' and all(x['pass_at_8']==1/40 for x in full['summary'])
        assert partial['status']=='incomplete' and partial['summary'][-1]['pass_at_8'] is None
        try:summarize(rows,fake+[fake[0]])
        except AssertionError:pass
        else:raise AssertionError('Duplicate rollout accepted')
    cap_tests=[] if live else await cap_contract_checks(root)
    assert hashes==sources()
    immutable(out/'audit.json',dict(status='PASS',source_files=hashes,live=live,records=records,
        cap_tests=cap_tests,
        checks=checks+['Exact SDK wire and effort','Fresh stage threads and immutable replay','No AGENTS or hidden reasoning in replay',
        'Full Qwen input survives pinned template','Legal transitions','Dynamic expected counts; missing/duplicate controls']))


def summarize(rows,results):
    expected={(a,eid,rep) for a,_,_ in ARMS for eid in rows for rep in range(1,9)}
    keys=[(r['arm'],r['environment_id'],r['repeat']) for r in results]
    assert len(keys)==len(set(keys)) and set(keys)<=expected
    summaries=[];per_target=[]
    for a,m,e in ARMS:
        selected=[r for r in results if r['arm']==a];target_rows=[]
        for eid,row in rows.items():
            trials=[r for r in selected if r['environment_id']==eid];hits=sum(r['pass'] for r in trials)
            complete=len(trials)==8
            item=dict(arm=a,environment_id=eid,target=row['target'],completed=len(trials),successes=hits,
                pass_at_8=int(hits>0) if complete else None,lower=int(hits>0),upper=int(hits>0 or not complete))
            target_rows.append(item);per_target.append(item)
        usages=[u for r in selected for u in r['usages']];done=len(selected)==len(rows)*8
        summaries.append(dict(arm=a,model=m,effort='native thinking' if a=='qwen-native' else e,
            completed=len(selected),expected=len(rows)*8,rollout_successes=sum(r['pass'] for r in selected),
            pass_at_8=sum(r['pass_at_8'] for r in target_rows)/len(rows) if done else None,
            pass_at_8_lower=sum(r['lower'] for r in target_rows)/len(rows),pass_at_8_upper=sum(r['upper'] for r in target_rows)/len(rows),
            targets_recovered=sum(r['successes']>0 for r in target_rows),
            output_limit_endings=sum(r.get('terminal_cause')=='output_token_limit' for r in selected),
            protocol_failures=sum(r['status']=='protocol_failure' for r in selected),
            voluntary_stops=sum(r['metrics']['termination_reason']=='model_stop' for r in selected),
            input_tokens=sum(u.get('inputTokens',0) for u in usages),cached_input_tokens=sum(u.get('cachedInputTokens',0) for u in usages),
            output_tokens=sum(u.get('outputTokens',0) for u in usages)))
    return dict(status='complete' if len(results)==len(expected) else 'incomplete',completed=len(results),
                expected=len(expected),summary=summaries,per_target=per_target)


def uncertainty(summary):
    # Bounds may identify old Qwen pass@8 despite its preserved missing label.
    targets=sorted({r['environment_id'] for r in summary['per_target']})
    values={a:[next(r['lower'] for r in summary['per_target'] if r['arm']==a and r['environment_id']==eid) for eid in targets] for a,_,_ in ARMS}
    if any(r['lower']!=r['upper'] for r in summary['per_target']):return {'status':'pending_unidentified_targets'}
    rng=random.Random(SEED);samples={a:[] for a in values};diffs={}
    pairs=[(ARMS[i][0],ARMS[j][0]) for i in range(4) for j in range(i+1,4)]
    for a,b in pairs:diffs[a+' minus '+b]=[]
    for _ in range(10000):
        ids=[rng.randrange(len(targets)) for _ in targets]
        means={a:sum(v[i] for i in ids)/len(ids) for a,v in values.items()}
        for a in samples:samples[a].append(means[a])
        for a,b in pairs:diffs[a+' minus '+b].append(means[a]-means[b])
    def ci(v):v=sorted(v);return [v[249],v[9749]]
    return dict(status='identified',unit='target',method='paired percentile target bootstrap',resamples=10000,seed=SEED,
        condition_95ci={a:ci(v) for a,v in samples.items()},paired_difference_95ci={a:ci(v) for a,v in diffs.items()})


def report(root,final=False):
    rows=load(root/'manifest.private.json')['environments']
    results=[load(p) for p in sorted((root/'episodes').glob('*/*/*/evaluation.private.json'))]
    old_rows=load(OLD/'manifest.private.json')['environments']
    old_results=[load(p) for p in sorted((OLD/'episodes').glob('*/*/*/evaluation.private.json'))]
    cohorts={'new40':summarize(rows,results),'original10':summarize(old_rows,old_results),
             'combined50':summarize({**old_rows,**rows},old_results+results)}
    if final:
        for value in cohorts.values():value['uncertainty']=uncertainty(value)
    random_summary=load(root/'random-baseline-summary.json') if (root/'random-baseline-summary.json').exists() else None
    save(root/'summary.json',dict(version=VERSION,cohorts=cohorts,random_baseline=random_summary))
    lines=['ELITE RECOVERY: 50-TARGET EXPANSION','',
        'Primary: 40 additional targets. Original 10 and combined 50 are separate cohorts.',
        'Four conditions; eight independent rollouts; 5% total assay cap includes free start; exact jumps 1/2/3.',
        'Only measured history and brief decision rationales replayed. Fresh SDK thread per stage.',
        'Qwen: native thinking, 131072 output tokens. New complete output-cap endings score prior committed assays.',
        'Original Qwen retains one unscored cap; target pass@8 is bounded and may still be identified.',
        'Cache scheduling: consecutive same-target/same-condition repeats, GPT concurrency12/Qwen4. No response reuse across rollouts.','']
    for name,cohort in cohorts.items():
        lines.extend([name,'Condition | Completed | Hit rollouts | Pass@8 bounds | Output-cap endings | Cached input'])
        for r in cohort['summary']:
            cache=r['cached_input_tokens']/r['input_tokens'] if r['input_tokens'] else 0
            lines.append(f"{r['arm']} | {r['completed']}/{r['expected']} | {r['rollout_successes']} | {r['pass_at_8_lower']:.1%}–{r['pass_at_8_upper']:.1%} | {r['output_limit_endings']} | {cache:.1%}")
        if random_summary:
            lines.append(f"Random full-budget control: pass@8 {random_summary['pass_at_8'][name]:.2%} (2048 rollouts per target, 256 groups of eight).")
        ci=cohort.get('uncertainty',{})
        if ci.get('status')=='identified':
            lines.append('Target bootstrap 95% intervals: '+', '.join(f'{a}: {v[0]:.1%} to {v[1]:.1%}' for a,v in ci['condition_95ci'].items()))
            lines.append('Paired differences (95% target bootstrap intervals): '+', '.join(f'{a}: {v[0]:+.1%} to {v[1]:+.1%}' for a,v in ci['paired_difference_95ci'].items()))
        lines.append('')
    lines.append('Random control always uses the available budget; model policies may stop voluntarily. The comparison matches action space and maximum budget, not actual assay spending. Original-cohort usage above excludes the unscored Qwen rollout; its complete traffic audit remains in the original comparison directory.')
    (root/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    return cohorts['new40']


def verify(root):
    count=base.verify(root)
    data=load(root/'verification.json');data['expected']=1280
    data['complete']=count==1280
    save(root/'verification.json',data)
    return data


def freeze(root):
    now=sources()
    for name in ('offline-audit','live-audit'):
        audit_result=load(root/name/'audit.json')
        assert audit_result['status']=='PASS' and audit_result['source_files']==now
    config=dict(version=VERSION,source_files=now,manifest_sha256=digest(root/'manifest.private.json'),
        audits={name:digest(root/name/'audit.json') for name in ('offline-audit','live-audit')},
        feasibility_sha256=digest(root/'budget-feasibility.private.json'),
        template_files={name:digest(root/name) for name in ('official-chat-template.jinja','template-source.json','official-tokenizer.json')},
        runtime_files={str(p.relative_to(root)):digest(p) for p in sorted((root/'runtime').rglob('*')) if p.is_file()},
        sdk_version=importlib.metadata.version('openai-codex'),sdk_executable_sha256=digest(gpt.sdk.base.sdk.executable()),
        codex_state=str(gpt.require_isolation()),concurrency={'codex':12,'qwen':4},
        schedule='target then condition then repeats1..8 in independent provider queues',
        output_limit_policy=load(root/'manifest.private.json')['output_limit_policy'],expected_episodes=1280)
    immutable(root/'configuration.json',config)
    for p,h in now.items():
        dest=root/'source'/Path(p).relative_to(HERE.parent);dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(p,dest)
        assert digest(dest)==h


async def run(root):
    freeze(root)
    lock=(root/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=load(root/'manifest.private.json')['environments'];base.codex=Adapter(root)
    queues={k:asyncio.Queue() for k in ('codex','qwen')};holds={k:asyncio.Event() for k in queues}
    for row in rows.values():
        for arm in ARMS:
            for rep in range(1,9):
                folder=root/'episodes'/arm[0]/f'repeat-{rep}'/row['environment_id']
                if not (folder/'evaluation.private.json').exists():queues['qwen' if arm[0]=='qwen-native' else 'codex'].put_nowait((row,arm,rep))
    save(root/'controller.json',dict(pid=os.getpid(),started_at_unix=time.time(),queued={k:q.qsize() for k,q in queues.items()}))
    async def worker(provider):
        queue=queues[provider]
        while not queue.empty() and not holds[provider].is_set():
            row,arm,rep=queue.get_nowait();folder=root/'episodes'/arm[0]/f'repeat-{rep}'/row['environment_id']
            try:
                try:result=await base.episode(root,row,arm,rep)
                except Exception as original_error:
                    if provider!='qwen':raise
                    try:result,evidence=inspect_limit(root,folder)
                    except Exception:raise original_error
                    evidence.update(predeclared_policy_sha256=digest(root/'configuration.json'),policy=VERSION)
                    immutable(folder/'output-limit-adjudication.json',evidence)
                    immutable(folder/'evaluation.private.json',result)
                print(json.dumps(dict(arm=arm[0],target=row['target'],repeat=rep,passed=result['pass'],assays=result['metrics']['additional_assays'],ending=result.get('terminal_cause',result['metrics']['termination_reason']))),flush=True)
            except Exception as error:
                holds[provider].set()
                save(folder/'infrastructure-interruption.json',dict(type=type(error).__name__,message=str(error),time=time.time()))
                print('INFRASTRUCTURE HOLD',provider,type(error).__name__,str(error),flush=True)
            report(root)
    await asyncio.gather(*(worker('codex') for _ in range(12)),*(worker('qwen') for _ in range(4)))
    verify(root);report(root,final=True)
    save(root/'controller-finished.json',dict(held={k:v.is_set() for k,v in holds.items()},remaining={k:q.qsize() for k,q in queues.items()},finished_at_unix=time.time()))


def baseline(root):
    """Finite graph random control; labels only used after the sampled action."""
    rows={**load(OLD/'manifest.private.json')['environments'],**load(root/'manifest.private.json')['environments']}
    output=root/'random-baseline';output.mkdir(exist_ok=True)
    for eid,row in rows.items():
        dest=output/(eid+'.json')
        if dest.exists():continue
        nodes,adj,elite=graph(row);ordered=sorted(nodes);ix={n:i for i,n in enumerate(ordered)}
        shells={}
        for n in ordered:
            seen={n};front={n};shells[n]=[]
            for _ in range(3):
                front=set().union(*(adj[x] for x in front))-seen;seen.update(front)
                shells[n].append(sum(1<<ix[x] for x in front))
        rng=random.Random(int(rank('baseline:'+eid),16));hits=[]
        for trial in range(2048):
            measured=[row['start_id']];mask=1<<ix[measured[0]];hit=measured[0] in elite
            replay=GapEpisode(row) if trial==0 else None
            for _ in range(row['additional_budget']):
                if hit:break
                options=[(n,j+1,s & ~mask) for n in measured for j,s in enumerate(shells[n]) if s & ~mask]
                if not options:break
                branch,jump,possible=rng.choice(options);k=rng.randrange(possible.bit_count())
                for _ in range(k):possible &= possible-1
                index=(possible & -possible).bit_length()-1;node=ordered[index]
                measured.append(node);mask|=1<<index;hit=node in elite
                if replay:
                    replay.assay(replay.node_to_id[branch],jump,replay.node_to_id[node])
                    assert replay.metrics()['pass_at_5pct']==hit
            hits.append(hit)
        groups=[int(any(hits[i:i+8])) for i in range(0,len(hits),8)]
        immutable(dest,dict(environment_id=eid,target=row['target'],trials=2048,seed=int(rank('baseline:'+eid),16),
            successes=sum(hits),pass_at_8=sum(groups)/len(groups),groups_of_eight=groups,
            protocol=load(root/'manifest.private.json')['random_baseline']))
        print('BASELINE',row['target'],sum(groups)/len(groups),flush=True)
    results={eid:load(output/(eid+'.json')) for eid in rows}
    old=set(load(OLD/'manifest.private.json')['environments'])
    cohorts={'original10':old,'new40':set(rows)-old,'combined50':set(rows)}
    immutable(root/'random-baseline-summary.json',dict(per_target=results,
        pass_at_8={name:sum(results[eid]['pass_at_8'] for eid in ids)/len(ids) for name,ids in cohorts.items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','audit','live-audit','freeze','run','report','verify','baseline'])
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();root=args.output.resolve()
    if args.action in ('audit','live-audit'):asyncio.run(audit(root,args.action=='live-audit'))
    elif args.action=='run':asyncio.run(run(root))
    elif args.action=='prepare':print(json.dumps({'targets':len(prepare(root)['environments'])}))
    elif args.action=='report':print(json.dumps(report(root,final=True)))
    elif args.action=='freeze':freeze(root)
    elif args.action=='verify':print(json.dumps(verify(root)))
    else:baseline(root)
