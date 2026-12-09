"""Durable, parallel, public-input-only Inkling budget sweep coordinator."""
from __future__ import annotations

import argparse
import asyncio
import copy
import fcntl
import gzip
import hashlib
import json
import math
import statistics
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from environment import Episode, InvalidAction, SYSTEM, canonical, digest, parse, save

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
WORKSPACE = REPO.parent
OUT = REPO / 'output/inkling-frontier-20261204'
PANEL = REPO / 'output/inkling-recovery-sweep-20261204-v2/panel'
PARENT = REPO / 'inkling_recovery_sweep_20261204_v2/source'
PYTHON = WORKSPACE / '.venv-tinker/bin/python'
BUDGETS = (5, 10, 20, 30, 50)
MODEL = 'thinkingmachines/Inkling-2-Mini:peft:65536:free'
PRICES_URL = 'https://tinker-docs.thinkingmachines.ai/tinker/models.json'


def read(path):
    return json.loads(Path(path).read_text())


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise RuntimeError('Frozen evidence changed: ' + str(path))
    else:
        save(path, value)


def source_hashes():
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(ROOT.glob('source/*.py'))} | {'README.md': digest(ROOT/'README.md')}


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = read(PANEL/'manifest.json')
    chosen = copy.deepcopy(manifest['environments'])
    assert len(chosen)==20 and len({r['target'].strip().casefold() for r in chosen})==20
    for row in chosen:
        path=PANEL/row['file']
        if digest(path)!=row['sha256']:raise RuntimeError('Matched input environment hash mismatch')
        dest=OUT/'panel'/row['file'];dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and digest(dest)!=row['sha256']:raise RuntimeError('Copied environment changed')
        if not dest.exists():dest.write_bytes(path.read_bytes())
    config = dict(protocol='inkling-full-frontier-onehop-20261204-v1', model=MODEL,
        budgets_percent=list(BUDGETS), targets=20, repeats=8, episodes=800, concurrency=64,
        seed=20261204, effort=0.2, temperature=1.0, top_p=1.0, top_k=-1,
        max_new_tokens=16384, max_sequence_tokens=65536, sample_timeout_seconds=1800,
        max_calls=90000, wall_hours=96,
        primary_metric='elite_recall_percent', aggregation='Equal environment weighting after equal repeat weighting',
        budget_rule='floor(percent*N/100) total measurements including the one supplied start',
        selection='Exact frozen parent panel: same 20 distinct protein targets, environment bytes, starts and outcome-independent compound ID keys',
        weights='Frozen base Inkling 2 Mini; no inherited adapter, training or prompt optimization',
        action_protocol='One direct assay selection from the full union of unmeasured one-hop neighbors of all measured compounds; no branch selection, cap or STOP',
        history='Fresh complete public input each assay; append-only acquired ledger with one saved rationale per accepted decision; volatile full frontier/budget/corrections last',
        source_manifest_sha256=digest(PANEL/'manifest.json'), source_files=source_hashes(),
        parent_source_sha256={n: digest(PARENT/n) for n in ('environment.py', 'worker.py')},
        worker_versions={'tinker':'0.40.1','tml-renderers':'0.5.0','torch':'2.15.0','numpy':'2.4.6'},
        parent_manifest_sha256=digest(PANEL/'manifest.json'),
        cache_layout='Stable shared system, stable assay context, chronological append-only acquired records, then current frontier and allowance; one base sampler client',
        minimum_valid_action_calls=sum((r['nodes']*b//100-1)*8 for r in chosen for b in BUDGETS))
    immutable(OUT/'panel/manifest.json', manifest)
    reference=read(PANEL.parent/'summary.json')
    immutable(OUT/'threehop-reference.private.json',dict(parent_run=str(PANEL.parent),
        parent_summary_sha256=digest(PANEL.parent/'summary.json'),summary=reference))
    immutable(OUT/'configuration.json', config)
    for name in config['source_files']:
        dest = OUT/'source_snapshot'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and digest(dest) != config['source_files'][name]:
            raise RuntimeError('Source snapshot changed')
        if not dest.exists():
            dest.write_bytes((ROOT/name).read_bytes())
    return config


def load():
    config = read(OUT/'configuration.json')
    if config['source_files'] != source_hashes():
        raise RuntimeError('Source changed after freeze; create a new run')
    rows, pools = {}, {}
    for r in read(OUT/'panel/manifest.json')['environments']:
        path = OUT/'panel'/r['file']
        if digest(path) != r['sha256']:
            raise RuntimeError('Frozen panel changed')
        rows[r['environment_id']] = r
        pools[r['environment_id']] = json.loads(gzip.decompress(path.read_bytes()))
    return config, rows, pools


def episode(row, data, budget):
    r = dict(row, budget_percent=budget, total_budget=len(data['nodes'])*budget//100)
    r['additional_budget'] = r['total_budget']-1
    return Episode(r, data)


def messages(ep, feedback=()):
    obs=ep.observation(feedback)
    out=[dict(role='system',content=SYSTEM+'\n\n'+obs['task']),
         dict(role='user',content=canonical(dict(record='assay_context',assay_context=obs['assay_context'],
             environment_compounds=obs['environment_compounds'])))]
    for index,measurement in enumerate(obs['assay_history']):
        record=dict(record='acquired_assay',assay_index=index,**measurement)
        if index:record['prior_decision_rationale']=obs['prior_decisions'][index-1]['rationale']
        out.append(dict(role='user',content=canonical(record)))
    # Insertion order is deliberate: identical frontier structures also precede
    # different budget allowances at the initial state across budget conditions.
    current=dict(record='current_state',available_choices=obs['available_choices'],stage=obs['stage'],
        stage_instructions=obs['stage_instructions'],
        total_measurements_allowed=obs['total_measurements_allowed'],measurements_used=obs['measurements_used'],
        measurements_remaining=obs['measurements_remaining'],response_token_limit=16384,
        response_token_limit_note='Maximum completion allowance, further bounded by remaining model context; observations are never truncated.')
    if feedback:current['correction_feedback']=list(feedback)
    out.append(dict(role='user',content=json.dumps(current,ensure_ascii=False,separators=(',',':'),allow_nan=False)))
    return out


def independent_score(ep):
    exact = {n['id']: n['measurement']['p_activity'] for n in ep.data['nodes']
        if n['measurement'].get('relation', '=') == '=' and n['measurement'].get('p_activity') is not None}
    threshold = max(exact.values())-math.log10(3)
    elites = {n for n,v in exact.items() if v >= threshold-1e-10}
    measured = set(ep.measured)
    assert len(measured) == len(ep.measured)
    recovered = len(measured & elites)
    start = int(ep.row['start_id'] in elites)
    return dict(elite_count=len(elites), elite_recovered=recovered,
        starting_elite_recall_percent=100*start/len(elites), elite_recall_percent=100*recovered/len(elites),
        within_episode_recall_change_pp=100*(recovered-start)/len(elites))


def independent_action(ep, action):
    """Check raw edges directly, without the runtime's frontier/adjacency code."""
    if action.get('action')!='assay' or set(action)!={'action','compound_id','rationale'}:
        raise InvalidAction('Return assay with exactly compound_id and rationale')
    c=action['compound_id'];node=ep.to_node.get(c) if type(c) is int else None
    measured=set(ep.measured)
    if node is None or node in measured:raise InvalidAction('Choose an unmeasured known compound')
    if not any((e['source']==node and e['target'] in measured) or
               (e['target']==node and e['source'] in measured) for e in ep.data['edges']):
        raise InvalidAction('Assay must be one graph edge from a measured compound')


def checked_score(ep):
    result = ep.score()
    for k,v in independent_score(ep).items():
        if not math.isclose(result[k], v, abs_tol=1e-9):
            raise RuntimeError('Independent score mismatch: '+k)
    return result


def seed_for(env_index, repeat, turn):
    # Identical sampling schedule across budgets; independent model contexts.
    return int(hashlib.sha256(f'inkling-sweep:20261204:{env_index}:{repeat}:{turn}'.encode()).hexdigest()[:15],16) % (2**31-1)


class PublicWorker:
    def __init__(self, config):
        self.config = config
        self.pending = {}
        self.next_id = 0
        self.write_lock = asyncio.Lock()

    async def start(self):
        (OUT/'empty').mkdir(exist_ok=True)
        self.log = (OUT/'sampling-worker.stderr.log').open('a')
        self.process = await asyncio.create_subprocess_exec(str(PYTHON), '-B', str(ROOT/'source/worker.py'),
            cwd=str(OUT/'empty'), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=self.log, limit=32*1024*1024)
        self.reader_task = asyncio.create_task(self.reader())

    async def reader(self):
        try:
            while line := await self.process.stdout.readline():
                result = json.loads(line)
                future = self.pending.pop(result['id'])
                if not future.done():
                    if result['ok']:
                        future.set_result(result['result'])
                    else:
                        future.set_exception(RuntimeError(result['error_type']+': '+result['error']))
            raise RuntimeError('Public sampling worker exited; inspect worker log')
        except Exception as exc:
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(exc)
            self.pending.clear()

    async def call(self, request):
        async with self.write_lock:
            rid = self.next_id
            self.next_id += 1
            future = asyncio.get_running_loop().create_future()
            self.pending[rid] = future
            payload = dict(request, config=self.config, id=rid)
            self.process.stdin.write((canonical(payload)+'\n').encode())
            await self.process.stdin.drain()
        return await asyncio.wait_for(future, self.config['sample_timeout_seconds']+180)

    async def close(self):
        self.process.stdin.close()
        try:
            await asyncio.wait_for(self.process.wait(), 45)
        except asyncio.TimeoutError:
            self.process.terminate()
            await self.process.wait()
        await self.reader_task
        self.log.close()


def scripted_action(ep):
    return dict(action='assay',compound_id=ep.observation()['available_choices'][0]['compound_id'],
        rationale='Measure a legal untested frontier analog.')


async def audit():
    config,rows,pools=load();worker=PublicWorker(config);await worker.start();checks=[]
    try:
        for budget in BUDGETS:
            for eid,row in rows.items():
                ep=episode(row,pools[eid],budget)
                checkpoints={0,1,max(0,ep.row['additional_budget']-1)}
                previous_public=None;previous_ids=None
                for index in range(ep.row['additional_budget']):
                    if index in checkpoints:
                        public=messages(ep)
                        rendered=await worker.call(dict(messages=public,seed=1,audit_only=True))
                        assert all(m['content'] in rendered['decoded'] for m in public)
                        assert all(x not in rendered['decoded'] for x in ('AGENTS.md','<environment_context>','elite_count','id_key','provenance_group','branch_options','exact_jumps'))
                        if previous_public is not None:
                            assert public[:len(previous_public)-1]==previous_public[:-1]
                        common=0
                        if previous_ids is not None:
                            for x,y in zip(previous_ids,rendered['input_ids']):
                                if x!=y:break
                                common+=1
                            assert common>500
                        checks.append(dict(environment_id=eid,budget_percent=budget,assays_already_committed=index,
                            input_tokens=len(rendered['input_ids']),shared_token_prefix_with_previous_checkpoint=common,
                            effective_max_new_tokens=rendered['effective_max_new_tokens']))
                        save(OUT/'offline-audit'/str(budget)/eid/(str(index)+'.json'),dict(messages=public,rendered=rendered))
                        previous_public,previous_ids=public,rendered['input_ids']
                    action=scripted_action(ep);independent_action(ep,action);ep.step(action)
                checked_score(ep)
    finally:await worker.close()
    result=dict(status='PASS',source_files=config['source_files'],live_model_calls=0,
        actual_renderer_checks=checks,distinct_targets=20,episodes=800,
        checks=['All 100 target/budget conditions: initial, after first assay, and late-budget actual Inkling rendering',
                'Complete public ledger and frontier, dynamic numerical budgets; AGENTS/private-label exclusion',
                'Append-only message prefix and actual common token prefix',
                'Independent raw-edge one-hop legality and full-pool exact elite scoring'])
    save(OUT/'audit.json',result);return result


def verify_episode(directory, row, data, budget):
    result = read(directory/'result.private.json')
    ep = episode(row, data, budget)
    feedback, rejections = [], 0
    for turn in range(result['calls']):
        d = directory/f'turn-{turn:04d}'
        receipt, request, response = read(d/'receipt.json'), read(d/'request.json'), read(d/'response.json')
        assert receipt['request_file_sha256'] == digest(d/'request.json')
        assert receipt['response_sha256'] == digest(d/'response.json')
        assert receipt['request_sha256'] == hashlib.sha256(canonical(request).encode()).hexdigest()
        assert request['messages'] == messages(ep,feedback)
        before = list(ep.measured)
        action, error = None, None
        if not response['ended_with_eos']:
            ep.ending = error = 'output_limit'
        else:
            try:
                if response.get('parse_error'):
                    raise InvalidAction(response['parse_error'])
                action = parse(response['text'])
                independent_action(ep,action)
                ep.step(action)
                feedback, rejections = [], 0
            except InvalidAction as exc:
                action, error = None, str(exc)
                rejections += 1
                feedback.append(dict(error=error,remaining_corrections=3-rejections))
                if rejections==3:
                    ep.ending='protocol_failure'
        saved = read(d/'transition.private.json')
        assert saved['before']==before and saved['after']==ep.measured
        assert saved['action']==action and saved['error']==error and saved['termination']==ep.terminal
    assert ep.terminal is not None
    for key,value in checked_score(ep).items():
        assert result[key] == value, key
    return True


def verify_all():
    config, rows, pools = load()
    count=0
    for path in (OUT/'episodes').glob('**/result.private.json'):
        r=read(path)
        if r['status']=='complete':
            verify_episode(path.parent,rows[r['environment_id']],pools[r['environment_id']],r['budget_percent'])
            count+=1
    return dict(status='PASS', independently_replayed_terminal_episodes=count, expected_episodes=config['episodes'],
        source_files=config['source_files'],checked_unix=time.time())


def report():
    config, rows, pools = load()
    by_budget = []
    results = [read(p) for p in (OUT/'episodes').glob('**/result.private.json')]
    for b in BUDGETS:
        per_env = []
        for eid,row in rows.items():
            values = [r for r in results if r['environment_id']==eid and r['budget_percent']==b]
            scored = [r for r in values if r['status']=='complete']
            starting = checked_score(episode(row, pools[eid], b))
            item = dict(environment_id=eid, target=row['target'], nodes=row['nodes'], total_budget=row['nodes']*b//100,
                starting_elite_recall_percent=starting['starting_elite_recall_percent'], elite_count=starting['elite_count'],
                expected_repeats=8, terminal_repeats=len(scored), interrupted_repeats=len(values)-len(scored),
                protocol_failures=sum(r.get('termination') in ('protocol_failure','output_limit') for r in scored))
            for field,key in [('elite_recall_percent','final_elite_recall_percent'),
                              ('within_episode_recall_change_pp','recall_change_pp'),
                              ('elite_recovered','mean_elites_recovered'),('measurements','mean_measurements')]:
                item[key] = sum(r[field] for r in scored)/len(scored) if scored else None
            per_env.append(item)
            item['rollout_sample_sd_pp'] = statistics.stdev(r['elite_recall_percent'] for r in scored) if len(scored)>1 else None
            item['nonzero_recovery_rollouts'] = sum(r['elite_recovered']>0 for r in scored)
        available = [r for r in per_env if r['terminal_repeats']]
        complete = len(available)==20 and all(r['terminal_repeats']==8 for r in available)
        row = dict(budget_percent=b, expected_episodes=160, terminal_episodes=sum(r['terminal_repeats'] for r in per_env),
            interrupted_episodes=sum(r['interrupted_repeats'] for r in per_env), status='complete' if complete else 'provisional',
            environments_with_scores=len(available), per_environment=per_env,
            protocol_failures=sum(r['protocol_failures'] for r in per_env))
        for key in ('starting_elite_recall_percent','final_elite_recall_percent','recall_change_pp','mean_measurements'):
            row[key] = sum(r[key] for r in available)/len(available) if available else None
        variable=[r for r in per_env if r['terminal_repeats']>1]
        degrees=sum(r['terminal_repeats']-1 for r in variable)
        row['within_target_pooled_sd_pp']=math.sqrt(sum((r['terminal_repeats']-1)*r['rollout_sample_sd_pp']**2 for r in variable)/degrees) if degrees else None
        repeat_means=[]
        for repeat in range(8):
            values=[r['elite_recall_percent'] for r in results if r['status']=='complete' and r['budget_percent']==b and r['repeat']==repeat]
            if len(values)==20:repeat_means.append(statistics.mean(values))
        row['panel_repeat_mean_sd_pp']=statistics.stdev(repeat_means) if len(repeat_means)>1 else None
        row['nonzero_recovery_rollouts']=sum(r['nonzero_recovery_rollouts'] for r in per_env)
        row['completed_targets_all_zero_recovery']=sum(r['terminal_repeats']==8 and r['mean_elites_recovered']==0 for r in per_env)
        reference=read(OUT/'threehop-reference.private.json')['summary']
        row['threehop_final_elite_recall_percent']=next(r['final_elite_recall_percent'] for r in reference['budgets'] if r['budget_percent']==b)
        row['onehop_minus_threehop_recall_pp']=row['final_elite_recall_percent']-row['threehop_final_elite_recall_percent'] if available else None
        by_budget.append(row)
    summary = dict(status='complete' if all(r['status']=='complete' for r in by_budget) else 'provisional',
        expected_episodes=800, terminal_episodes=sum(r['terminal_episodes'] for r in by_budget),
        aggregation=config['aggregation'], incomplete='Provisional macro means include only environments/repeats with terminal policy outcomes; interruptions are excluded, never zero-filled.',
        budgets=by_budget, updated_unix=time.time())
    if (OUT/'usage.json').exists():
        usage=read(OUT/'usage.json')
        summary['cache']=dict(input_tokens=usage['input_tokens'],prompt_cache_hit_tokens=usage['prompt_cache_hit_tokens'],
            cache_hit_percent=100*usage['prompt_cache_hit_tokens']/usage['input_tokens'] if usage['input_tokens'] else None)
    save(OUT/'summary.json', summary)
    lines = ['Inkling full-frontier one-hop recovery versus assay budget', '', 'Status: '+summary['status'],
        '20 distinct protein targets; 8 repeats per environment and budget; maximum 64 in-flight model calls.',
        'Allowance: floor(percent*N/100), including the supplied starting measurement.',
        'Primary metric: full-pool exact elite recall; equal environment weighting after repeat means.',
        'Provisional means exclude missing/infrastructure-interrupted repeats; policy failures remain scored and counted.', '',
        'Budget | terminal/expected | start recall % | final recall % | change pp | within-target SD pp | three-hop recall % | policy failures']
    fmt = lambda v: '--' if v is None else f'{v:.3f}'
    for r in by_budget:
        lines.append(f"{r['budget_percent']}% | {r['terminal_episodes']}/160 | {fmt(r['starting_elite_recall_percent'])} | {fmt(r['final_elite_recall_percent'])} | {fmt(r['recall_change_pp'])} | {fmt(r['within_target_pooled_sd_pp'])} | {fmt(r['threehop_final_elite_recall_percent'])} | {r['protocol_failures']}")
    if 'cache' in summary:
        lines += ['',f"Provider-reported prompt cache hits: {summary['cache']['prompt_cache_hit_tokens']} / {summary['cache']['input_tokens']} input tokens ({fmt(summary['cache']['cache_hit_percent'])}%)."]
    (OUT/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    return summary


async def run():
    config, rows, pools = load()
    audit_record = read(OUT/'audit.json')
    if audit_record['status'] != 'PASS' or audit_record['source_files'] != config['source_files']:
        raise RuntimeError('Source-matched offline renderer audit is required')
    # Check the official stable pricing interface, not a cached historical price.
    fetched = subprocess.run(['curl','-fsSL','--max-time','30',PRICES_URL], check=True, capture_output=True)
    prices = json.loads(fetched.stdout)
    price = next(p for p in prices if p['tinker_id']==MODEL)
    if any(float(price[k].replace('$','')) != 0 for k in ('prefill','cached_prefill','sample')):
        raise RuntimeError('Free model pricing changed; no paid fallback')
    save(OUT/'pricing-check.json',dict(url=PRICES_URL, checked_unix=time.time(), model=price))
    usage_path = OUT/'usage.json'
    usage = read(usage_path) if usage_path.exists() else dict(started=time.time(), calls=0, output_tokens=0, input_tokens=0, prompt_cache_hit_tokens=0, reserved_tokens=0)
    worker = PublicWorker(config)
    await worker.start()
    preflight = await worker.call(dict(initialize_only=True))
    save(OUT/f"session-{int(time.time())}.json", preflight)
    save(OUT/'lifecycle.json',dict(status='running', pid=os.getpid(), started=time.time(), concurrency=config['concurrency']))
    semaphore = asyncio.Semaphore(config['concurrency'])
    active, maximum_active = 0, 0
    event_log = (OUT/'events.jsonl').open('a', buffering=1)

    async def one(env_index, eid, budget, repeat):
        nonlocal active, maximum_active
        ep = episode(rows[eid], pools[eid], budget)
        key = f'{budget:02d}/{env_index:02d}-{eid}/repeat-{repeat}'
        directory = OUT/'episodes'/key
        if (directory/'result.private.json').exists() and read(directory/'result.private.json')['status']=='complete':
            verify_episode(directory, rows[eid], pools[eid], budget)
            return
        previous = directory/'result.private.json'
        if previous.exists():
            immutable(directory/('interruption-'+str(int(time.time()))+'.json'), read(previous))
            previous.unlink()
        feedback, rejections, turn = [], 0, 0
        try:
            while not ep.terminal:
                public = messages(ep, feedback)
                request = dict(messages=public,seed=seed_for(env_index,repeat,turn))
                call_dir = directory/f'turn-{turn:04d}'
                record_path, pending = call_dir/'receipt.json', call_dir/'pending.json'
                async with semaphore:
                    if record_path.exists():
                        record = read(record_path)
                        if record['request_sha256'] != hashlib.sha256(canonical(request).encode()).hexdigest():
                            raise RuntimeError('Replay request drift')
                        response = read(call_dir/'response.json')
                        if digest(call_dir/'response.json') != record['response_sha256']:
                            raise RuntimeError('Saved response evidence changed')
                    else:
                        if pending.exists():
                            raise RuntimeError('Unresolved sampling request; no automatic duplicate')
                        if usage['calls'] >= config['max_calls'] or time.time() >= usage['started']+config['wall_hours']*3600:
                            raise RuntimeError('Bounded run limit reached')
                        immutable(call_dir/'request.json',request)
                        save(pending,dict(started=time.time(),request_sha256=digest(call_dir/'request.json')))
                        usage['calls'] += 1
                        usage['reserved_tokens'] += config['max_new_tokens']
                        save(usage_path,usage)
                        active += 1
                        maximum_active = max(maximum_active,active)
                        save(OUT/'concurrency.json',dict(active=active, maximum_active=maximum_active, limit=config['concurrency'], updated_unix=time.time()))
                        try:
                            response = await worker.call(request)
                        finally:
                            active -= 1
                        immutable(call_dir/'response.json',response)
                        usage['output_tokens'] += response['output_tokens']
                        usage['input_tokens'] += response['input_tokens']
                        usage['prompt_cache_hit_tokens'] += response['prompt_cache_hit_tokens']
                        usage['reserved_tokens'] -= config['max_new_tokens']
                        save(usage_path,usage)
                        record = dict(request_sha256=hashlib.sha256(canonical(request).encode()).hexdigest(),
                            request_file_sha256=digest(call_dir/'request.json'), response_sha256=digest(call_dir/'response.json'))
                        immutable(record_path,record)
                        pending.unlink()
                entry = dict(stage=ep.observation()['stage'], action=None, error=None, before=list(ep.measured))
                if not response['ended_with_eos']:
                    ep.ending = 'output_limit'
                    entry['error'] = 'output_limit'
                else:
                    try:
                        if response.get('parse_error'):
                            raise InvalidAction(response['parse_error'])
                        action = parse(response['text'])
                        independent_action(ep,action)
                        ep.step(action)
                        entry['action'] = action
                        feedback, rejections = [], 0
                    except InvalidAction as exc:
                        rejections += 1
                        entry['error'] = str(exc)
                        feedback.append(dict(error=str(exc), remaining_corrections=3-rejections))
                        if rejections == 3:
                            ep.ending = 'protocol_failure'
                entry.update(after=list(ep.measured), termination=ep.terminal)
                immutable(call_dir/'transition.private.json',entry)
                save(directory/'progress.private.json',dict(turn=turn, measurements=len(ep.measured), total_budget=ep.row['total_budget'],
                    metrics=checked_score(ep), target=rows[eid]['target'], budget_percent=budget, repeat=repeat))
                event_log.write(canonical(dict(key=key,turn=turn,measurements=len(ep.measured),termination=ep.terminal,time=time.time()))+'\n')
                turn += 1
            result = dict(status='complete', environment_id=eid, target=rows[eid]['target'], budget_percent=budget,
                repeat=repeat, seed_schedule='Matched across budgets', calls=turn, **checked_score(ep))
            immutable(directory/'result.private.json',result)
            print(canonical(dict(event='episode_terminal',key=key,termination=ep.terminal,recall=result['elite_recall_percent'])),flush=True)
        except Exception as exc:
            save(directory/'result.private.json',dict(status='interrupted',environment_id=eid,target=rows[eid]['target'],
                budget_percent=budget,repeat=repeat,error_type=type(exc).__name__,error=str(exc),partial_metrics=checked_score(ep)))
            print(canonical(dict(event='episode_interrupted',key=key,error=str(exc))),flush=True)

    async def heartbeat():
        while True:
            value = report()
            save(OUT/'heartbeat.json',dict(updated_unix=time.time(),active=active,maximum_active=maximum_active,
                calls=usage['calls'],output_tokens=usage['output_tokens'],terminal_episodes=value['terminal_episodes']))
            await asyncio.sleep(30)

    heartbeat_task = asyncio.create_task(heartbeat())
    try:
        # Interleave all targets and budgets before later repeats, with a call-level semaphore.
        # FIFO call-level admission prevents long 50% episodes monopolizing workers.
        await asyncio.gather(*(one(i,eid,b,r) for r in range(8) for i,eid in enumerate(rows) for b in BUDGETS))
    finally:
        heartbeat_task.cancel()
        await asyncio.gather(heartbeat_task,return_exceptions=True)
        await worker.close()
        event_log.close()
        verified = verify_all()
        save(OUT/'replay-audit.json', verified)
        value = report()
        save(OUT/'lifecycle.json',dict(status=value['status'],pid=os.getpid(),finished=time.time(),terminal_episodes=value['terminal_episodes']))
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=['prepare','audit','run','report','verify'])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command in ('prepare','run','audit'):
        lock = (OUT/'coordinator.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.command=='prepare':
        value = prepare()
        print(canonical(dict(episodes=value['episodes'],targets=value['targets'],calls=value['minimum_valid_action_calls'])))
    elif args.command=='audit':
        value = asyncio.run(audit())
        print(canonical(dict(status=value['status'],renderer_checks=len(value['actual_renderer_checks']))))
    elif args.command=='run':
        asyncio.run(run())
    elif args.command=='verify':
        value = verify_all()
        save(OUT/'replay-audit.json', value)
        print(canonical(value))
    else:
        value = report()
        print(canonical(dict(status=value['status'],terminal_episodes=value['terminal_episodes'])))


if __name__=='__main__':
    main()
