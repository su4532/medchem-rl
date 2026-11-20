"""All references and visible rationales; fresh SDK inference state per decision."""
from __future__ import annotations

import argparse
import asyncio
import collections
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
from frontier_protocol import decision_record
from memory_benchmark import ContextEpisode
import memory_history_pilot as previous
import memory_history_sdk as sdk

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'memory-rationale-pilot-20261113'
PARENT = previous.ROOT
ARMS = previous.ARMS
CODE = previous.CODE + ['memory_rationale_pilot.py', 'memory_rationale_preflight.py']


def transcript(history, current):
    """Only public prompts and final JSON decisions can enter visible history."""
    if not history:
        return current
    chunks = ['Visible transcript of this single ongoing assay episode. '
              'Earlier menus are historical; answer only the final current update.']
    for i, item in enumerate(history):
        assert set(item) == {'role', 'content'}
        assert item['role'] == ('user' if i % 2 == 0 else 'assistant')
        chunks.append(f'BEGIN HISTORICAL {item["role"].upper()} MESSAGE {i + 1}\n'
                      + item['content'] + f'\nEND HISTORICAL MESSAGE {i + 1}')
    chunks.append('BEGIN CURRENT USER UPDATE\n' + current + '\nEND CURRENT USER UPDATE')
    return '\n\n'.join(chunks)


def request(obs, refs, history, model):
    base = previous.request(obs, refs, not history, model)
    # Keep the original public update, including its reminder, verbatim in the
    # supplied transcript. The developer instruction explains its representation.
    return dict(base, prompt=transcript(history, base['prompt']),
                public_update=base['prompt'], retained_rationales=len(history) // 2)


def append_history(history, req, rec):
    answer = rec['response']['output'][0]['content'][0]['text']
    history.extend([dict(role='user', content=req['public_update']),
                    dict(role='assistant', content=answer)])


def prepare():
    if (ROOT / 'run.json').exists():
        raise RuntimeError('Experiment already frozen')
    old = previous.check()
    ROOT.mkdir(exist_ok=True)
    for name in ['manifest.private.json', 'selection.json']:
        shutil.copy2(PARENT / name, ROOT / name)
    runtime = ROOT / 'runtime'
    runtime.mkdir(exist_ok=True)
    (runtime / 'empty').mkdir(exist_ok=True)
    for name in ['model-catalog.json', 'instructions.txt']:
        shutil.copy2(PARENT / 'runtime' / name, runtime / name)
    settings = json.loads((PARENT / 'runtime/settings.json').read_text())
    for key in ['model_catalog_json', 'model_instructions_file']:
        settings[key] = str(runtime / Path(settings[key]).name)
    save(runtime / 'settings.json', settings)
    instructions = (PARENT / 'instructions.txt').read_text().replace(
        'This is one continuing episode. The initial context and all prior messages remain in this thread.',
        'This is one continuing episode represented by the supplied visible transcript. '
        'Its initial context, all prior public updates, decisions, and brief rationales are retained. '
        'No prior internal reasoning is supplied. References to messages remaining in this thread '
        'mean their text is preserved in the supplied transcript.')
    (ROOT / 'instructions.txt').write_text(instructions)
    (ROOT / 'preflight').mkdir(exist_ok=True)
    (ROOT / 'source').mkdir(exist_ok=True)
    for name in CODE:
        shutil.copy2(HERE / name, ROOT / 'source' / name)
    cfg = dict(version='all-reference-visible-rationale-v1', repeats=3,
        environments=10, planned_episodes=60, arms=ARMS, effort='high', concurrency=4,
        treatment='Exactly the prior pilot reference packs, including pool overlaps; brief rationales retained, prior opaque reasoning excluded.',
        history='Fresh SDK thread per decision, containing the complete visible public transcript in a user message. Only public updates and final JSON choices/rationales are copied. No previous_response_id, resumed model thread, or reasoning item is supplied to inference.',
        comparisons='Primary descriptive paired comparison to the completed all-reference/native-history pilot on the same 10 environments and three repeats. Visible history is serialized inside a user message rather than native message roles; inference time and global instructions can also differ. This is not a perfectly isolated reasoning-context switch. Historical no-reference and one-reference arms are secondary comparisons. Small coverage-selected panel is exploratory.',
        sdk_prompt_note=old['sdk_prompt_note'], environment=old['environment'],
        failures=old['failures'], authentication=old['authentication'],
        sdk_version=old['sdk_version'], runtime_binary=sdk.executable(),
        runtime_sha256=digest(sdk.executable()),
        inputs={str(p): digest(p) for p in [PARENT/'run.json', PARENT/'results.json',
            PARENT/'per_episode.csv', PARENT/'context_growth.csv', ROOT/'manifest.private.json',
            ROOT/'selection.json', ROOT/'instructions.txt']},
        runtime_files={str(p):digest(p) for p in runtime.glob('*') if p.is_file()},
        code={name:digest(HERE/name) for name in CODE},
        global_instructions_sha256=digest(Path.home()/'.codex/AGENTS.md'),
        created_at_unix=time.time())
    save(ROOT/'run.json',cfg)
    print(json.dumps(dict(status='prepared',episodes=60,environments=10,repeats=3)))


def check(require_audit=True):
    cfg=json.loads((ROOT/'run.json').read_text())
    assert digest(sdk.executable())==cfg['runtime_sha256']
    for name,sha in cfg['code'].items(): assert digest(HERE/name)==sha,name
    for group in ['inputs','runtime_files']:
        for path,sha in cfg[group].items(): assert digest(path)==sha,path
    assert digest(Path.home()/'.codex/AGENTS.md')==cfg['global_instructions_sha256']
    if require_audit:
        audit=json.loads((ROOT/'preflight/sdk-audit/audit.json').read_text())
        assert audit['status']=='PASS' and audit['executable_sha256']==cfg['runtime_sha256']
        assert json.loads((ROOT/'preflight/replay-validation.json').read_text())['status']=='PASS'
    return cfg


async def archive_decision(thread, prefix):
    info=(await thread.read(include_turns=False)).thread.model_dump(mode='json',by_alias=True)
    path=Path(str(prefix)+'.rollout.jsonl')
    shutil.copy2(info['path'],path)
    records=[json.loads(line) for line in path.read_text().splitlines()]
    items=[r['payload'] for r in records if r.get('type')=='response_item']
    answers=[i for i in items if i.get('type')=='message' and i.get('role')=='assistant']
    assert len(answers)==1, 'A fresh decision thread contained multiple assistant answers'
    reasoning=[i for i in items if i.get('type')=='reasoning']
    assert not any(r.get('type')=='compacted' for r in records)
    save(Path(str(prefix)+'.history-evidence.json'),dict(thread_id=thread.id,
        rollout_sha256=digest(path),assistant_answers=1,compacted_records=0,
        generated_reasoning_items=len(reasoning),
        generated_opaque_reasoning_items=sum(bool(i.get('encrypted_content')) for i in reasoning),
        prior_reasoning_items_supplied=0))


async def episode(client,row,arm,model,rep,stopped):
    path=ROOT/f'replicate-{rep}'/arm/row['environment_id']
    path.mkdir(parents=True,exist_ok=True)
    ep=ContextEpisode(row); failure=None; history=[]
    while not ep.observation()['terminated']:
        obs=ep.observation();idx=obs['query_count'];prefix=path/f'step-{idx:03d}'
        req=request(obs,row['all_references'],history,model)
        previous.immutable(Path(str(prefix)+'.request.json'),req)
        fp=Path(str(prefix)+'.failure.json')
        if fp.exists(): failure=json.loads(fp.read_text());break
        rp=Path(str(prefix)+'.response.json')
        if rp.exists():
            rec=json.loads(rp.read_text())
            if not Path(str(prefix)+'.history-evidence.json').exists():
                thread=await client.thread_resume(rec['thread_id'],include_turns=False)
                await archive_decision(thread,prefix)
        else:
            if stopped.is_set() or (ROOT/'PAUSE_REQUESTED').exists():return 'paused'
            if shutil.disk_usage(ROOT).free<2*2**30:raise RuntimeError('Less than 2 GiB free')
            if Path(str(prefix)+'.thread.json').exists():
                raise RuntimeError('Interrupted fresh-thread creation: inspect before resuming')
            thread=await sdk.start_thread(client,model,ROOT/'runtime',(ROOT/'instructions.txt').read_text())
            save(Path(str(prefix)+'.thread.json'),dict(thread_id=thread.id,model=model,
                decision_index=idx,effort='high',created_at_unix=time.time()))
            rec=await asyncio.wait_for(sdk.call(thread,req,prefix),timeout=900)
            await archive_decision(thread,prefix)
            print(json.dumps(dict(event='decision',arm=arm,replicate=rep,
                environment=row['environment_id'],decision=idx,
                input_tokens=rec['token_usage']['last']['inputTokens'],
                retained_rationales=req['retained_rationales'])),flush=True)
        try: decision=decision_record(rec['response'],obs)
        except (ValueError,json.JSONDecodeError) as exc:
            failure=dict(kind='invalid_model_output',message=str(exc),decision_index=idx,
                         response_sha256=digest(rp));save(fp,failure);break
        action={'action':decision['action']};transition=ep.step(action)
        previous.immutable(Path(str(prefix)+'.transition.json'),dict(decision_index=idx,
            observation=obs,action=action,rationale=decision['rationale'],transition=transition,
            response_sha256=digest(rp)))
        append_history(history,req,rec)
        save(path/'state.private.json',dict(episode=ep.state(),status='running',updated_at_unix=time.time()))
    result=dict(status='model_failure' if failure else 'complete',arm=arm,model=model,effort='high',
        replicate=rep,environment=row['environment_id'],target_group=row['target_overlay']['probe_target_id'],
        reference_count=len(row['all_references']),metrics=ep.evaluation(),failure=failure)
    previous.immutable(path/'evaluation.private.json',result)
    print(json.dumps(dict(event='episode_complete',arm=arm,replicate=rep,
        environment=row['environment_id'],reward=result['metrics']['net_reward'],
        queries=result['metrics']['query_count'],status=result['status'])),flush=True)
    return result['status']


async def run(limit=None):
    cfg=check()
    login=subprocess.run([sdk.executable(),'login','status'],capture_output=True,text=True)
    if login.returncode or 'Logged in using ChatGPT' not in login.stdout+login.stderr:
        raise RuntimeError('Existing ChatGPT sign-in required')
    rows=json.loads((ROOT/'manifest.private.json').read_text())['environments']
    jobs=[(row,arm,model,rep) for rep in range(1,4) for row in rows.values() for arm,model in ARMS]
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
                    stopped.set();error=dict(arm=job[1],replicate=job[3],environment=job[0]['environment_id'],
                        error=str(exc),traceback=traceback.format_exc())
                    errors.append(error);save(ROOT/'infrastructure-errors.json',errors)
                    (ROOT/'PAUSE_REQUESTED').write_text('Infrastructure error: inspect evidence before resume.\n')
                    print(json.dumps(dict(event='infrastructure_error',**error)),flush=True)
                    return 'infrastructure_error'
        statuses=await asyncio.gather(*(one(job) for job in jobs))
    save(ROOT/'run-status.json',dict(status='paused' if errors or 'paused' in statuses else 'finished_requested_jobs',
        counts=dict(collections.Counter(statuses)),finished_at_unix=time.time()))
    return bool(errors)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','check'])
    p.add_argument('--limit',type=int);args=p.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='check':print(json.dumps(check(),indent=2))
    else:
        with (ROOT/'runner.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            raise SystemExit(int(asyncio.run(run(args.limit))))
