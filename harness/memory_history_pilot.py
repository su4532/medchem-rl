"""Ten-environment all-verified-recall + native-history pilot; no proxy calls."""
from __future__ import annotations

import argparse
import asyncio
import collections
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

from benchmark import digest, save
from frontier_protocol import decision_record, request_for
from memory_benchmark import ContextEpisode, ROOT as PREVIOUS, RECALL, RULE
from memory_benchmark_prepare import evidence_rank
import memory_history_sdk as sdk

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'memory-history-pilot-20261112'
ARMS = [('astra-high', 'gpt-6-astra'), ('luna-high', 'gpt-6-luna')]
CODE = ['memory_history_pilot.py','memory_history_sdk.py','memory_benchmark.py',
        'memory_benchmark_prepare.py','frontier_benchmark.py','frontier_protocol.py',
        'menu.py','run.py','context.py','benchmark.py']


def public_reference(ligand, row):
    e = min(ligand['evidence'], key=lambda e: evidence_rank(ligand['target_id'], e))
    return dict(name=ligand['display_name'], isomeric_smiles=ligand['reference_smiles'],
        target=row['target_overlay']['adjudicated_target'],
        source='External reference: deposited structure and target activity checked against source records.',
        background_activity='A source reports '+e['endpoint']+' <=100 nM; this is an external assay, not an episode measurement.',
        evidence_type=e['evidence_tier'], source_assay_scope=e['assay_title'],
        context_limitation=e['context_status'])


def instructions():
    row = next(iter(json.loads((PREVIOUS/'manifest.private.json').read_text())['environments'].values()))
    text = request_for(ContextEpisode(row).observation(), 'gpt-6-astra', 'high')['instructions']
    text = text.replace('Previous rationales and internal reasoning are not carried into the next input; the full acquired measurement ledger is.',
        'This is one continuing episode. The initial context and all prior messages remain in this thread. '
        'Subsequent updates provide only newly measured results and the latest menu and reward state. '
        'Use the accumulated measurement ledger and prior conclusions; only the latest menu is actionable.')
    return text + ' ' + RULE + ' All reference ligands are background supplied once at the start of the episode.'


def prepare(repeats=3):
    if (ROOT/'run.json').exists():
        raise RuntimeError('Pilot already frozen')
    manifest = json.loads((PREVIOUS/'manifest.private.json').read_text())
    ligands = json.loads((RECALL/'filtered-ligands.json').read_text())
    counts = collections.Counter(l['target_id'] for l in ligands)
    by = collections.defaultdict(list)
    for row in manifest['environments'].values():
        tid = row['target_overlay'].get('probe_target_id')
        if counts[tid]: by[tid].append(row)
    groups = sorted(by, key=lambda t: (counts[t],t))
    selected = [groups[round(i*(len(groups)-1)/9)] for i in range(10)]
    rows = {}; selection = []
    for tid in selected:
        row = copy.deepcopy(min(by[tid], key=lambda r: hashlib.sha256(
            ('all-memory-history-pilot-v1/'+r['environment_id']).encode()).hexdigest()))
        row.pop('memory_reference', None)
        target_ligands = sorted((l for l in ligands if l['target_id']==tid), key=lambda l:l['cid'])
        row['all_references'] = [public_reference(l,row) for l in target_ligands]
        rows[row['environment_id']] = row
        selection.append(dict(environment=row['environment_id'], target_id=tid,
            target=row['target_overlay']['adjudicated_target'], references=len(target_ligands),
            cids=[l['cid'] for l in target_ligands],
            same_target_exact_pool_overlap_cids=[l['cid'] for l in target_ligands if l['exact_benchmark_pool_overlap']],
            this_environment_exact_pool_overlap_cids=[l['cid'] for l in target_ligands
                if any(x.get('environment_id')==row['environment_id'] for x in l['exact_benchmark_pool_overlap'])]))
    save(ROOT/'manifest.private.json',dict(environments=rows))
    save(ROOT/'selection.json',dict(method='Ten evenly spaced ranks of the 69 covered target groups, ordered by verified recalled-compound count then target ID. One environment per target selected by SHA256(all-memory-history-pilot-v1/environment_id). No outcome-based selection.',
                                    targets=selection))
    (ROOT/'instructions.txt').write_text(instructions()+'\n')
    protocol = dict(version='all-memory-native-history-pilot-v1',repeats=repeats,
        environments=10,planned_episodes=10*len(ARMS)*repeats,arms=ARMS,effort='high',
        treatment='All source-supported recalled names with externally verified structures, including any pool overlaps. No additional recall probes.',
        history='One persistent SDK thread per episode. Initial full state and reference pack once; subsequent state deltas, previous assistant decisions, and native opaque reasoning history retained by runtime. No extracted hidden chain of thought is requested or displayed.',
        context='Record actual input/cache/output/reasoning tokens and model context window each turn. Cumulative processed tokens are separate from current input size. Compaction is an infrastructure stop requiring review, not silently accepted as full-history retention.',
        comparisons='Descriptive paired comparisons against prior no-reference and one-reference stateless runs on exactly these 10 environments. Multiple changes (reference count, history, prompt representation, SDK/runtime/time) prevent attribution to either intervention alone. Small coverage-selected panel is not a population estimate.',
        sdk_prompt_note='App-server retains the existing global AGENTS instructions, unlike the frozen exec transport. They are included in measured input tokens. They expose no benchmark outcomes and all tools are disabled. User configuration and managed authentication remain unchanged.',
        environment='Same frozen starts, seeds, opaque IDs, candidate sampler, menu size 8, max 75 decisions and reward gain minus 0.01/assay.',
        failures='Completed invalid output is a scored model failure; never resample. Infrastructure errors open global pause; no application-level retries. Preserve raw SDK notifications and own thread rollout.',
        concurrency=4,authentication='Existing ChatGPT sign-in; no credentials copied; no UW proxy or paid API fallback.',
        sdk_version='0.168.0',runtime_binary=sdk.executable(),runtime_sha256=digest(sdk.executable()),
        inputs={str(p):digest(p) for p in [PREVIOUS/'manifest.private.json', RECALL/'filtered-ligands.json',
             ROOT/'manifest.private.json',ROOT/'selection.json',ROOT/'instructions.txt']},
        runtime_files={str(p):digest(p) for p in (ROOT/'runtime').glob('*') if p.is_file()},
        code={name:digest(HERE/name) for name in CODE},
        created_at_unix=time.time())
    save(ROOT/'run.json',protocol)
    print(json.dumps({'episodes':protocol['planned_episodes'],'selection':selection},indent=2))


def check():
    cfg = json.loads((ROOT/'run.json').read_text())
    assert digest(sdk.executable())==cfg['runtime_sha256']
    for name,sha in cfg['code'].items(): assert digest(HERE/name)==sha, name
    for group in ['inputs','runtime_files']:
        for p,sha in cfg[group].items(): assert digest(p)==sha,p
    audit=json.loads((ROOT/'preflight/sdk-audit-final/audit.json').read_text())
    assert audit['status']=='PASS' and audit['executable_sha256']==cfg['runtime_sha256']
    return cfg


def request(obs, refs, first, model):
    schema=request_for(obs,model,'high')['text']['format']['schema']
    if first:
        payload=dict(observation=obs,reference_ligands=refs)
    else:
        payload=dict(episode_update={k:copy.deepcopy(obs[k]) for k in
            ['query_count','remaining_budget','candidates','terminated','termination_reason',
             'best_p_activity','reward_state','available_actions']},
            newly_measured=copy.deepcopy(obs['observed'][-1:]),
            reminder='Prior context, references and measured results remain in this thread. Only the current menu is available.')
    return dict(model=model,effort='high',prompt=json.dumps(payload,ensure_ascii=False,separators=(',',':')),schema=schema)


def immutable(path, value):
    if path.exists():
        assert json.loads(path.read_text())==value, str(path)
    else: save(path,value)


async def archive_thread(thread, path):
    read=await thread.read(include_turns=False)
    info=read.thread.model_dump(mode='json',by_alias=True)
    save(path/'thread-metadata.json',info)
    rollout=Path(info['path'])
    shutil.copy2(rollout,path/'thread-rollout.jsonl')
    records=[json.loads(line) for line in rollout.read_text().splitlines()]
    reasoning=[r['payload'] for r in records if r.get('type')=='response_item' and r.get('payload',{}).get('type')=='reasoning']
    save(path/'history-evidence.json',dict(thread_id=thread.id,rollout_sha256=digest(path/'thread-rollout.jsonl'),
        reasoning_items=len(reasoning),opaque_reasoning_items=sum(bool(r.get('encrypted_content')) for r in reasoning),
        compacted_records=sum(r.get('type')=='compacted' for r in records)))


async def episode(client, row, arm, model, rep, stopped):
    path=ROOT/f'replicate-{rep}'/arm/row['environment_id'];path.mkdir(parents=True,exist_ok=True)
    ep=ContextEpisode(row);failure=None;thread=None;cfg=check()
    while not ep.observation()['terminated']:
        obs=ep.observation();idx=obs['query_count'];prefix=path/f'step-{idx:03d}'
        req=request(obs,row['all_references'],idx==0,model)
        immutable(Path(str(prefix)+'.request.json'),req)
        failure_path=Path(str(prefix)+'.failure.json')
        if failure_path.exists():failure=json.loads(failure_path.read_text());break
        response_path=Path(str(prefix)+'.response.json')
        if response_path.exists():rec=json.loads(response_path.read_text())
        else:
            if stopped.is_set() or (ROOT/'PAUSE_REQUESTED').exists():return 'paused'
            if shutil.disk_usage(ROOT).free<2*2**30:raise RuntimeError('Less than 2 GiB free')
            if thread is None:
                marker=path/'thread.json'
                if marker.exists():
                    tid=json.loads(marker.read_text())['thread_id']
                    thread=await client.thread_resume(tid,include_turns=True)
                    # A resume must contain exactly the decisions already on disk.
                    history=await thread.read(include_turns=True)
                    turns=history.thread.turns
                    if len(turns)!=idx or any(str(t.status.value)!='completed' for t in turns):
                        raise RuntimeError('Saved SDK history does not match replay; inspect before proceeding')
                else:
                    if idx:raise RuntimeError('Missing persistent thread for completed decisions')
                    thread=await sdk.start_thread(client,model,ROOT/'runtime',(ROOT/'instructions.txt').read_text())
                    save(marker,dict(thread_id=thread.id,model=model,effort='high',created_at_unix=time.time()))
            rec=await asyncio.wait_for(sdk.call(thread,req,prefix),timeout=900)
            print(json.dumps(dict(event='decision',arm=arm,replicate=rep,environment=row['environment_id'],
                decision=idx,input_tokens=rec['token_usage']['last']['inputTokens'],
                output_tokens=rec['token_usage']['last']['outputTokens'])),flush=True)
        try:decision=decision_record(rec['response'],obs)
        except (ValueError,json.JSONDecodeError) as exc:
            failure=dict(kind='invalid_model_output',message=str(exc),decision_index=idx,
                         response_sha256=digest(response_path))
            save(failure_path,failure);break
        action={'action':decision['action']};transition=ep.step(action)
        immutable(Path(str(prefix)+'.transition.json'),dict(decision_index=idx,observation=obs,
            action=action,rationale=decision['rationale'],transition=transition,response_sha256=digest(response_path)))
        save(path/'state.private.json',dict(episode=ep.state(),status='running',updated_at_unix=time.time()))
    result=dict(status='model_failure' if failure else 'complete',arm=arm,model=model,effort='high',
        replicate=rep,environment=row['environment_id'],target_group=row['target_overlay']['probe_target_id'],
        reference_count=len(row['all_references']),metrics=ep.evaluation(),failure=failure)
    immutable(path/'evaluation.private.json',result)
    if thread is not None:await archive_thread(thread,path)
    print(json.dumps(dict(event='episode_complete',arm=arm,replicate=rep,environment=row['environment_id'],
        reward=result['metrics']['net_reward'],queries=result['metrics']['query_count'],status=result['status'])),flush=True)
    return result['status']


async def run(limit=None):
    cfg=check()
    login=subprocess.run([sdk.executable(),'login','status'],capture_output=True,text=True)
    if login.returncode or 'Logged in using ChatGPT' not in login.stdout+login.stderr:
        raise RuntimeError('Existing ChatGPT sign-in required')
    rows=json.loads((ROOT/'manifest.private.json').read_text())['environments']
    jobs=[(row,arm,model,rep) for rep in range(1,cfg['repeats']+1) for row in rows.values() for arm,model in ARMS]
    jobs.sort(key=lambda j:hashlib.sha256(f'history-v1/{j[3]}/{j[0]["environment_id"]}/{j[1]}'.encode()).digest())
    if limit is not None:jobs=jobs[:limit]
    semaphore=asyncio.Semaphore(cfg['concurrency']);stopped=asyncio.Event();errors=[]
    save(ROOT/'runner.json',dict(pid=os.getpid(),started_at_unix=time.time(),limit=limit,concurrency=cfg['concurrency']))
    async with sdk.AsyncCodex(sdk.configuration(ROOT/'runtime')) as client:
        async def one(job):
            async with semaphore:
                if stopped.is_set():return 'paused'
                try:return await episode(client,*job,stopped)
                except Exception as exc:
                    stopped.set();error=dict(arm=job[1],replicate=job[3],environment=job[0]['environment_id'],error=str(exc),traceback=traceback.format_exc())
                    errors.append(error);save(ROOT/'infrastructure-errors.json',errors)
                    (ROOT/'PAUSE_REQUESTED').write_text('Infrastructure error: inspect saved events before resume.\n')
                    print(json.dumps(dict(event='infrastructure_error',**error)),flush=True)
                    return 'infrastructure_error'
        statuses=await asyncio.gather(*(one(job) for job in jobs))
    save(ROOT/'run-status.json',dict(status='paused' if errors or 'paused' in statuses else 'finished_requested_jobs',
        counts=dict(collections.Counter(statuses)),finished_at_unix=time.time()))
    return bool(errors)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run','check'])
    parser.add_argument('--repeats',type=int,default=3);parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.action=='prepare':prepare(args.repeats)
    elif args.action=='check':print(json.dumps(check(),indent=2))
    else:
        with (ROOT/'runner.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            raise SystemExit(int(asyncio.run(run(args.limit))))
