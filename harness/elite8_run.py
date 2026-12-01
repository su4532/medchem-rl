"""Fresh 10-target, four-condition, eight-rollout elite recovery comparison."""
from __future__ import annotations

import argparse
import ast
import asyncio
import copy
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import time
from collections import defaultdict, deque

from benchmark import digest, save
import elite8_codex as codex
from gap95_protocol import GapEpisode, public, render_input, branch_decision, selection_decision, InvalidToolCall
from gap95_run import immutable, history_row

HERE = Path(__file__).resolve().parent
ARMS = [('luna-high', 'gpt-6-luna', 'high'), ('astra-high', 'gpt-6-astra', 'high'),
        ('qwen-native', codex.qwen.MODEL, 'high'), ('astra-low', 'gpt-6-astra', 'low')]
REPEATS = 8


def sources():
    pending = [HERE / name for name in ('elite8_run.py', 'elite8_codex.py', 'elite8_qwen.py',
                                       'elite8_preflight.py', 'isolated_codex.py')]
    visited = set()
    while pending:
        path = pending.pop().resolve()
        if path in visited: continue
        visited.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([x.name for x in node.names] if isinstance(node, ast.Import) else
                     [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in names:
                p = HERE / (name.split('.')[0] + '.py')
                if p.exists(): pending.append(p)
    visited.update((HERE.parent / 'pilot/medchem_env').glob('*.py'))
    visited.update((HERE / 'pocket_explorer').glob('*.py'))
    return {str(p): digest(p) for p in sorted(visited)}


def prepare(run):
    run.mkdir(parents=True, exist_ok=True)
    src = HERE / 'gap95-panel-20261122/pilot-manifest.private.json'
    old = json.loads(src.read_text())
    rows = {eid: row for eid, row in old['environments'].items() if row['stratum'] == 'gap95'}
    assert len(rows) == len({r['target'] for r in rows.values()}) == len({r['provenance_group'] for r in rows.values()}) == 10
    manifest = dict(version=codex.VERSION, source_manifest=str(src), source_manifest_sha256=digest(src),
        selection='Reuse all 10 preselected gap95 pilot targets; no selection by observed model outcomes.',
        elite_rule=old['success_rule'], gap_rule=old['gap_rule'], budget_rule=old['budget_rule'],
        start_policy=old['start_policy'], reward=old['reward'],
        history='Fresh SDK thread each stage; only measured history and brief branch/selection rationales replayed.',
        action_space='Choose measured branch and exact graph distance 1, 2, or 3, then any unmeasured endpoint in that shell.',
        pass_at_8='Mean over 10 targets of indicator(any elite recovery in 8 independent fresh rollouts).',
        arms=[dict(arm=a, model=m, effort='native thinking' if a=='qwen-native' else e) for a,m,e in ARMS],
        repeats=REPEATS, environments=rows, expected_episodes=320)
    immutable(run / 'manifest.private.json', manifest)
    if not (run / 'runtime/settings.json').exists():
        codex.prepare_runtime(run / 'runtime')
        catpath = run / 'runtime/model-catalog.json'
        cat = json.loads(catpath.read_text())
        q = copy.deepcopy(next(m for m in cat['models'] if m['slug'] == 'gpt-6-astra'))
        q.update(slug=codex.qwen.MODEL, display_name='Qwen native thinking', model_messages=None,
            base_instructions=codex.sdk.POLICY_INSTRUCTIONS, context_window=131072,
            max_context_window=131072, input_modalities=['text'], use_responses_lite=False,
            supports_experimental_context=False, supports_image_detail_original=False, node_repl_disabled=True)
        cat['models'].append(q); save(catpath, cat)
        settings_path = run / 'runtime/settings.json'
        settings = json.loads(settings_path.read_text())
        for name in ('node_repl', 'computer-use'):
            settings.update({f'mcp_servers.{name}.command': '/usr/bin/false',
                             f'mcp_servers.{name}.args': [], f'mcp_servers.{name}.env': {},
                             f'mcp_servers.{name}.env_vars': [], f'mcp_servers.{name}.enabled': False})
        save(settings_path, settings)
    for eid, row in rows.items():
        assert digest(row['path']) == row['sha256']
        immutable(run / 'previews' / (eid + '.json'), public(GapEpisode(row), []))
    return manifest


async def decision(run, folder, ep, history, arm, cycle, stage, branch=None):
    _, model, effort = arm
    feedback = []; usages = []
    for attempt in range(3):
        base = folder / f'cycle-{cycle:03d}' / stage / f'attempt-{attempt+1}'
        value = public(ep, history, branch, feedback or None)
        immutable(base / 'input.json', value)
        prompt = render_input(value)
        p = base / 'input.txt'
        if p.exists() and p.read_text() != prompt: raise RuntimeError('Prompt replay drift')
        if not p.exists(): p.write_text(prompt)
        response = await codex.call(run / 'runtime', base, value, model, effort=effort)
        usages.append(dict(cycle=cycle, stage=stage, attempt=attempt+1, **response['token_usage']['last']))
        try:
            result = branch_decision(response['calls'], ep) if stage == 'branch' else selection_decision(response['calls'], ep, branch)
            immutable(base / 'decision.json', result)
            return result, usages
        except (InvalidToolCall, json.JSONDecodeError) as exc:
            error = dict(error_type=type(exc).__name__, message=str(exc), rejected_calls=response['calls'], remaining_corrections=2-attempt)
            immutable(base / 'rejection.json', error); feedback.append(error)
    return None, usages


async def episode(run, row, arm, rep):
    folder = run / 'episodes' / arm[0] / f'repeat-{rep}' / row['environment_id']
    ep = GapEpisode(row); history = []; usages = []; failure = None
    while ep.termination_reason is None:
        cycle = ep.engine.query_count
        branch, u = await decision(run, folder, ep, history, arm, cycle, 'branch'); usages += u
        if branch is None: failure = 'invalid_branch_after_three_attempts'; break
        if branch['tool'] == 'stop':
            ep.stop(); immutable(folder / f'cycle-{cycle:03d}/stop.json', dict(decision=branch)); break
        selected, u = await decision(run, folder, ep, history, arm, cycle, 'selection', branch); usages += u
        if selected is None: failure = 'invalid_selection_after_three_attempts'; break
        trans = ep.assay(branch['branch_compound_id'], branch['exact_jumps'], selected['compound_id'])
        immutable(folder / f'cycle-{cycle:03d}/transition.private.json', dict(branch=branch, selected=selected, transition=trans))
        history.append(history_row(branch, selected))
        save(folder / 'progress.json', dict(assays=ep.engine.query_count, budget=ep.engine.budget))
    result = dict(status='protocol_failure' if failure else 'complete', failure=failure,
        environment_id=row['environment_id'], arm=arm[0], model=arm[1], effort=arm[2], repeat=rep,
        metrics=ep.metrics(), history=history, usages=usages)
    result['pass'] = result['metrics']['pass_at_5pct']
    immutable(folder / 'evaluation.private.json', result)
    return result


def summarize(rows, results):
    keys = [(r['arm'], r['environment_id'], r['repeat']) for r in results]
    expected_keys = {(a, eid, rep) for a,_,_ in ARMS for eid in rows for rep in range(1,9)}
    assert len(keys) == len(set(keys)) and set(keys) <= expected_keys
    summaries = []; per_target = []
    for arm, model, effort in ARMS:
        selected = [r for r in results if r['arm'] == arm]
        target_rows = []
        for eid, row in rows.items():
            trials = [r for r in selected if r['environment_id'] == eid]
            complete = len(trials) == REPEATS
            hits = sum(r['pass'] for r in trials)
            record = dict(arm=arm, environment_id=eid, target=row['target'], completed=len(trials),
                          successes=hits, pass_at_8=int(hits>0) if complete else None,
                          repeats={str(r['repeat']):r['pass'] for r in sorted(trials,key=lambda r:r['repeat'])})
            target_rows.append(record); per_target.append(record)
        all_done = len(selected) == 80
        usages = [u for r in selected for u in r['usages']]
        summaries.append(dict(arm=arm, model=model, effort='native thinking' if arm=='qwen-native' else effort,
            completed=len(selected), expected=80, rollout_successes=sum(r['pass'] for r in selected),
            rollout_success_rate=sum(r['pass'] for r in selected)/len(selected) if selected else None,
            targets_with_8_rollouts=sum(x['completed']==8 for x in target_rows),
            targets_recovered_so_far=sum(x['successes']>0 for x in target_rows),
            pass_at_8=sum(x['pass_at_8'] for x in target_rows)/10 if all_done else None,
            protocol_failures=sum(r['status']=='protocol_failure' for r in selected),
            voluntary_stops=sum(r['metrics']['termination_reason']=='model_stop' for r in selected),
            input_tokens=sum(u.get('inputTokens',0) for u in usages),
            cached_input_tokens=sum(u.get('cachedInputTokens',0) for u in usages),
            output_tokens=sum(u.get('outputTokens',0) for u in usages)))
    return dict(status='complete' if len(results)==320 else 'incomplete', completed=len(results),
                expected=320, summary=summaries, per_target=per_target)


def report(run):
    manifest=json.loads((run/'manifest.private.json').read_text()); rows=manifest['environments']
    results=[json.loads(p.read_text()) for p in sorted((run/'episodes').glob('*/*/*/evaluation.private.json'))]
    result=summarize(rows,results); save(run/'summary.json',result)
    lines=['ELITE RECOVERY PASS@8 — 2026-11-26', '',
           '10 distinct preselected gap95 targets; 8 fresh independent rollouts per condition.',
           'Elite = exact potency within 3x of the best exact compound. Optima resolved against censored bounds.',
           'Budget = floor(0.05*N) total measurements including the free start.',
           'Measured-branch selection plus exact graph jump of 1, 2, or 3; all endpoints in chosen shell available.',
           'Fresh SDK thread each stage; only measured history and brief decision rationales carry forward.',
           'Success is hidden during each episode. Reward and voluntary STOP follow the frozen gap95 protocol.',
           'Pass@8 = fraction of 10 targets with at least one successful rollout among eight.',
           'Qwen uses provider-native thinking, 65,536 output-token cap, temperature 0.6; no high/low control.',
           f"Status: {result['status']}; {result['completed']}/320 completed; interrupted episodes are not failures.", '',
           'Condition | Completed | Successful rollouts | Pass@8 | Protocol failures']
    for r in result['summary']:
        p='pending' if r['pass_at_8'] is None else f"{r['targets_recovered_so_far']}/10 ({r['pass_at_8']:.0%})"
        lines.append(f"{r['arm']} | {r['completed']}/80 | {r['rollout_successes']}/{r['completed']} | {p} | {r['protocol_failures']}")
    lines+=['','Target | N | Total/additional budget | Elite compounds | Luna high / Astra high / Qwen native / Astra low successes (completed)']
    for eid,row in rows.items():
        raw=json.loads(Path(row['path']).read_text())
        elite=sum(n['measurement'].get('p_activity') is not None and
                  n['measurement']['p_activity']>=row['best_exact_pactivity']-math.log10(3)-1e-10 for n in raw['nodes'])
        trials=[next(r for r in result['per_target'] if r['environment_id']==eid and r['arm']==a) for a,_,_ in ARMS]
        cells=' / '.join(f"{r['successes']} ({r['completed']}/8)" for r in trials)
        lines.append(f"{row['target']} | {row['nodes']} | {row['total_budget']}/{row['additional_budget']} | {elite} | {cells}")
    lines+=['','Targets are the unit of pass@8; 320 rollouts are not 320 independent targets.',
            'This reuses a previously studied 10-target panel and is a pilot comparison, not a held-out generalization estimate.',
            'Raw requests/responses remain private evidence; prior hidden reasoning and free-form assistant prose are never replayed.']
    (run/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    return result


def verify(run):
    rows=json.loads((run/'manifest.private.json').read_text())['environments']; count=0
    for eid,row in rows.items():
        assert digest(row['path'])==row['sha256']
        raw=json.loads(Path(row['path']).read_text()); nodes={n['id']:n for n in raw['nodes']}; adj=defaultdict(set)
        for e in raw['edges']: adj[e['source']].add(e['target']); adj[e['target']].add(e['source'])
        vals={n:x['measurement']['p_activity'] for n,x in nodes.items() if x['measurement'].get('p_activity') is not None}
        elite={n for n,v in vals.items() if v>=max(vals.values())-math.log10(3)-1e-10}
        mapping=GapEpisode(row).id_to_node; distances={}
        for p in (run/'episodes').glob(f'*/*/{eid}/evaluation.private.json'):
            r=json.loads(p.read_text()); measured=[row['start_id']]; seen=set(measured); ep=GapEpisode(row)
            for h in r['history']:
                b,c=mapping[h['branch_compound_id']],mapping[h['compound_id']]
                assert b in seen and c not in seen
                if b not in distances:
                    d={b:0}; q=deque([b])
                    while q:
                        n=q.popleft()
                        for x in adj[n]:
                            if x not in d: d[x]=d[n]+1; q.append(x)
                    distances[b]=d
                assert distances[b][c]==h['exact_jumps']
                measured.append(c);seen.add(c)
                ep.assay(h['branch_compound_id'],h['exact_jumps'],h['compound_id'])
            if r['metrics']['termination_reason']=='model_stop':ep.stop()
            assert ep.metrics()==r['metrics']
            first=next((i for i,n in enumerate(measured) if n in elite),None)
            assert r['pass']==(first is not None and first<=row['additional_budget'])
            assert len(measured)<=row['total_budget'] and r['metrics']['first_hit_additional_assays']==first
            count+=1
    save(run/'verification.json',dict(status='PASS',episodes=count,expected=320,
        checks=['Replay metrics','Raw-edge independent shortest paths','Raw-label elite membership',
                'Unique assays and measured branch points','5% includes free start','Pass@8 aggregation keys']))
    return count


def freeze(run):
    audit=json.loads((run/'offline-audit/audit.json').read_text()); now=sources()
    assert audit['status']=='PASS' and audit['source_files']==now
    config=dict(version=codex.VERSION,source_files=now,arms=ARMS,repeats=8,expected_episodes=320,
        manifest_sha256=digest(run/'manifest.private.json'),audit_sha256=digest(run/'offline-audit/audit.json'),
        sdk_version=importlib.metadata.version('openai-codex'),sdk_executable_sha256=digest(codex.sdk.base.sdk.executable()),
        runtime_files={str(p.relative_to(run)):digest(p) for p in sorted((run/'runtime').rglob('*')) if p.is_file()},
        codex_state=str(codex.require_isolation()),concurrency={'codex':12,'qwen':4})
    # JSON arrays normalize tuples before immutable comparison.
    immutable(run/'configuration.json',json.loads(json.dumps(config)))
    for p,sha in now.items():
        dest=run/'source'/Path(p).relative_to(HERE.parent);dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(p,dest)
        assert digest(dest)==sha


async def launch(run, only=None, limit=None):
    freeze(run)
    lock=(run/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=json.loads((run/'manifest.private.json').read_text())['environments']
    save(run/'controller.json',dict(pid=os.getpid(),started_at_unix=time.time(),only=only,limit=limit))
    queues={'codex':asyncio.Queue(),'qwen':asyncio.Queue()}; holds={k:asyncio.Event() for k in queues}
    counts=defaultdict(int)
    for rep in range(1,9):
        for row in rows.values():
            for arm in ARMS:
                if only and arm[0] not in only:continue
                if (run/'episodes'/arm[0]/f'repeat-{rep}'/row['environment_id']/'evaluation.private.json').exists():continue
                if limit is not None and counts[arm[0]]>=limit:continue
                counts[arm[0]]+=1
                queues['qwen' if arm[0]=='qwen-native' else 'codex'].put_nowait((row,arm,rep))
    async def worker(provider):
        queue=queues[provider]
        while not queue.empty() and not holds[provider].is_set():
            row,arm,rep=queue.get_nowait(); folder=run/'episodes'/arm[0]/f'repeat-{rep}'/row['environment_id']
            try:
                r=await episode(run,row,arm,rep)
                print(json.dumps(dict(arm=arm[0],repeat=rep,target=row['target'],passed=r['pass'],assays=r['metrics']['additional_assays'])),flush=True)
            except Exception as e:
                holds[provider].set();save(folder/'infrastructure-interruption.json',dict(type=type(e).__name__,message=str(e),time=time.time()))
                print('INFRASTRUCTURE HOLD',provider,arm[0],type(e).__name__,str(e),flush=True)
            report(run)
    report(run)
    await asyncio.gather(*(worker(p) for p,n in [('codex',12),('qwen',4)] for _ in range(n)))
    verify(run); value=report(run);print(json.dumps(dict(status=value['status'],completed=value['completed'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','report','verify'])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--only',nargs='+');p.add_argument('--limit',type=int)
    a=p.parse_args();run=a.output.resolve()
    if a.action=='prepare':prepare(run)
    elif a.action=='run':asyncio.run(launch(run,a.only,a.limit))
    elif a.action=='verify':print(verify(run))
    else:print(json.dumps(report(run),indent=2))
