"""Versioned Luna correction runner; original benchmark evidence stays frozen."""
from __future__ import annotations

import argparse
import ast
import asyncio
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess

from benchmark import digest, save
from hybrid_effort_benchmark import immutable, usage_record
import hybrid_effort_protocol as original
import hybrid_effort_codex as original_codex
import luna_retry_codex as codex
from luna_retry_protocol import (VERSION, MAX_ATTEMPTS, CleanContextEpisode,
    InvalidToolCall, canonical, decision, fingerprint, public_input, rejection,
    render_input)

HERE = Path(__file__).resolve().parent


def source_paths():
    pending = [Path(__file__), HERE/'luna_retry_preflight.py', HERE/'tests/test_luna_retry.py']
    visited = set()
    while pending:
        path = pending.pop().resolve()
        if path in visited:
            continue
        visited.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([n.name for n in node.names] if isinstance(node, ast.Import) else
                     [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in names:
                child = HERE/(name.split('.')[0]+'.py')
                if child.exists():
                    pending.append(child)
    visited.update((HERE.parent/'pilot/medchem_env').glob('*.py'))
    return sorted(visited)


def prepare(root, parent, audit, abort_scope):
    if root.exists():
        raise FileExistsError('Choose a new correction-run directory')
    prior = json.loads((parent/'configuration.json').read_text())
    assert prior['models'] == ['gpt-6-luna'] and prior['effort'] == 'high'
    assert prior['references'] == 'none' and prior['modes'] == ['rationale_only']
    hashes = {str(p):digest(p) for p in source_paths()}
    audited = json.loads(audit.read_text())
    assert audited['status'] == 'PASS' and audited['source_files'] == hashes
    assert audited['sdk_executable_sha256'] == digest(codex.sdk.executable())
    root.mkdir(parents=True)
    shutil.copy2(parent/'manifest.private.json', root/'manifest.private.json')
    shutil.copy2(audit, root/'wire-audit.json')
    codex.prepare_runtime(root/'runtime')
    for path in source_paths():
        target = root/'source'/path.relative_to(HERE.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path,target)
    save(root/'configuration.json',dict(protocol=VERSION, model='gpt-6-luna', effort='high',
        repeats=prior['repeats'], references='none', mode='rationale_only', max_attempts=3,
        abort_scope=abort_scope, parent_root=str(parent), parent_configuration_sha256=digest(parent/'configuration.json'),
        manifest_sha256=digest(root/'manifest.private.json'), source_files=hashes,
        wire_audit_sha256=digest(root/'wire-audit.json'), sdk_executable_sha256=digest(codex.sdk.executable()),
        runtime_files={str(p):digest(p) for p in (root/'runtime').glob('*') if p.is_file()},
        interpretation='Protocol amendment. Completed legacy episodes remain labeled; old valid prefixes are replayed without re-querying. New decisions use the three-attempt rule.'))
    (root/'PROTOCOL.txt').write_text(
        'Luna high only: one initial attempt plus up to two corrections at each decision.\n'
        'Rejected actions do not change the state, spend an assay or expose unmeasured outcomes.\n'
        'Each correction gets the same current public state, prior valid rationales, and rejected calls with error feedback in a fresh isolated SDK thread.\n'
        'Failed-attempt feedback is discarded after a valid decision. No prior hidden reasoning is carried.\n'
        f'Three invalid attempts abort scope: {abort_scope}.\n'
        'Transport errors are infrastructure interruptions, never policy retries. Every attempt and token receipt is retained.\n'
        'The original Luna scheduler drains before this runner acquires its lock. Historical results and source are not rewritten.\n')


def check(root):
    c=json.loads((root/'configuration.json').read_text())
    assert c['protocol'] == VERSION and c['max_attempts'] == MAX_ATTEMPTS
    assert c['manifest_sha256'] == digest(root/'manifest.private.json')
    assert c['wire_audit_sha256'] == digest(root/'wire-audit.json')
    assert c['sdk_executable_sha256'] == digest(codex.sdk.executable())
    assert c['parent_configuration_sha256'] == digest(Path(c['parent_root'])/'configuration.json')
    for group in ('source_files','runtime_files'):
        for p,sha in c[group].items():
            assert digest(p) == sha, p
    return c


def adopt_parent(root, row, repeat, config):
    """Replay committed original transitions; preserve one rejected first attempt."""
    ep=CleanContextEpisode(row); history=[]; rejections=[]; hashes={}
    parent=config.get('parent_root')
    if not parent:
        return ep,history,rejections,None
    directory=Path(parent)/'episodes/rationale_only'/f'repeat-{repeat}'/'gpt-6-luna'/row['environment_id']
    steps=sorted(directory.glob('decision-*'))
    for index,step in enumerate(steps):
        obs=ep.observation()
        assert not obs['terminated']
        assert json.loads((step/'input.json').read_text()) == original.public_input(obs,[],history)
        if not (step/'response.json').exists():
            raise RuntimeError('Original Luna decision has an unresolved response; review evidence before continuing')
        response=original_codex.cached_result(step)
        for name in ('input.json','response.json','rollout.jsonl','events.jsonl'):
            hashes[str(step/name)]=digest(step/name)
        try:
            parsed=decision(response['calls'],obs)
        except InvalidToolCall as exc:
            assert index == len(steps)-1 and not (step/'transition.private.json').exists()
            rejections=[rejection(1,response['calls'],exc,obs)]
            break
        transition=ep.step({'action':parsed['action']})
        recorded=json.loads((step/'transition.private.json').read_text())
        assert recorded['decision'] == parsed and recorded['transition'] == transition
        hashes[str(step/'transition.private.json')]=digest(step/'transition.private.json')
        history.append(dict(decision=index+1,action=parsed['action'],rationale=parsed['rationale']))
    source=dict(path=str(directory), committed_decisions=len(history), rejected_attempts=len(rejections),
                evidence=hashes, legacy_complete=ep.observation()['terminated']) if steps else None
    return ep,history,rejections,source


def trigger_abort(root, config, failure):
    if config['abort_scope'] == 'episode':
        return
    if not (root/'abort.json').exists():
        save(root/'abort.json',dict(kind='three_invalid_attempts',scope=config['abort_scope'],**failure))
    if config['abort_scope'] == 'panel':
        panel=Path(config['parent_root']).parent
        if not (panel/'controller-hold.json').exists():
            save(panel/'controller-hold.json',dict(kind='luna_three_invalid_attempts',amendment=str(root),**failure))
        record=json.loads((panel/'launcher-process.json').read_text())
        pid=record['pid']
        command=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True).stdout
        if command:
            if str(panel) not in command or 'hybrid_effort_panel.py' not in command:
                raise RuntimeError('Parent process identity changed; refusing to signal another process')
            os.kill(pid,signal.SIGINT)


async def episode(root,row,repeat,config,*,policy=None,overrides=None):
    directory=root/'episodes'/f'repeat-{repeat}'/row['environment_id']
    directory.mkdir(parents=True,exist_ok=True)
    ep,history,inherited_rejections,source=adopt_parent(root,row,repeat,config)
    if source:
        immutable(directory/'adoption.private.json',source)
    index=len(history); usage=[]
    while not ep.observation()['terminated']:
        if (root/'abort.json').exists():
            return dict(status='run_aborted',metrics=ep.evaluation())
        obs=ep.observation(); before=ep.state()
        rejections=list(inherited_rejections); inherited_rejections=[]
        step=directory/f'decision-{index:03d}'
        step.mkdir(exist_ok=True)
        chosen=None
        for attempt in range(len(rejections)+1,MAX_ATTEMPTS+1):
            if (root/'abort.json').exists():
                return dict(status='run_aborted',metrics=ep.evaluation())
            public=public_input(obs,[],history,rejections=rejections)
            attempt_dir=step/f'attempt-{attempt:02d}'
            attempt_dir.mkdir(exist_ok=True)
            immutable(attempt_dir/'input.json',public)
            text=render_input(public); p=attempt_dir/'input.txt'
            if p.exists() and p.read_text() != text:
                raise RuntimeError('Saved correction prompt changed')
            if not p.exists(): p.write_text(text)
            if policy is None:
                response=await codex.call(root/'runtime',attempt_dir,public,'gpt-6-luna',overrides,effort='high')
            else:
                response_path=attempt_dir/'test-response.json'
                if response_path.exists(): response=json.loads(response_path.read_text())
                else:
                    response=await policy(public,attempt_dir)
                    immutable(response_path,response)
            record=usage_record(index+1,response.get('token_usage'),provider='codex')
            record['attempt']=attempt
            usage.append(record)
            save(directory/'attempt-usage.json',dict(attempts=usage))
            if (root/'abort.json').exists():
                immutable(attempt_dir/'captured-after-abort.json',dict(response_sha256=fingerprint(response)))
                return dict(status='run_aborted',metrics=ep.evaluation())
            try:
                chosen=decision(response['calls'],obs)
            except InvalidToolCall as exc:
                rejected=rejection(attempt,response['calls'],exc,obs)
                immutable(attempt_dir/'invalid-action.json',rejected)
                rejections.append(rejected)
                assert ep.state() == before
                if attempt == MAX_ATTEMPTS:
                    failure=dict(episode=str(directory),decision=index,invalid_attempts=3,rejections=rejections)
                    immutable(step/'protocol-failure.json',failure)
                    result=dict(status='protocol_failure',failure=failure,metrics=ep.evaluation(),adoption=source)
                    immutable(directory/'evaluation.private.json',result)
                    trigger_abort(root,config,failure)
                    return result
            else:
                transition=ep.step({'action':chosen['action']})
                immutable(step/'transition.private.json',dict(attempt=attempt,input_sha256=fingerprint(public),
                    response_sha256=fingerprint(response),decision=chosen,transition=transition))
                save(directory/'state.private.json',ep.state())
                history.append(dict(decision=index+1,action=chosen['action'],rationale=chosen['rationale']))
                index+=1
                break
    result=dict(status='complete',metrics=ep.evaluation(),adoption=source,
                legacy_complete=bool(source and source['legacy_complete']))
    immutable(directory/'evaluation.private.json',result)
    return result


def report(root,config,rows):
    counts=Counter(); legacy=0; calls=0; invalid=0
    for repeat in range(1,config['repeats']+1):
        for eid in rows:
            d=root/'episodes'/f'repeat-{repeat}'/eid
            p=d/'evaluation.private.json'
            if p.exists():
                value=json.loads(p.read_text()); counts[value['status']]+=1
                legacy+=bool(value.get('legacy_complete'))
            elif (d/'infrastructure-interruption.json').exists(): counts['interrupted']+=1
            elif d.exists(): counts['started']+=1
            else: counts['pending']+=1
    calls=len(list((root/'episodes').glob('repeat-*/*/decision-*/attempt-*/response.json')))
    invalid=len(list((root/'episodes').glob('repeat-*/*/decision-*/attempt-*/invalid-action.json')))
    done=counts['complete']+counts['protocol_failure']
    value=dict(updated=datetime.now(timezone.utc).isoformat(),protocol=VERSION,model='gpt-6-luna',effort='high',
        status='aborted' if (root/'abort.json').exists() else 'held' if (root/'controller-hold.json').exists() else 'finished' if done==len(rows)*config['repeats'] else 'running',
        total_episodes=len(rows)*config['repeats'],counts=dict(counts),legacy_completed_episodes=legacy,
        new_model_calls=calls,new_invalid_attempts=invalid,abort_scope=config['abort_scope'])
    save(root/'summary.json',value)
    parent=Path(config['parent_root']).parent
    old=parent/'summary.json'
    if old.exists():
        base=json.loads(old.read_text())
        save(root/'combined-summary.json',dict(updated=value['updated'],
            astra={k:v for k,v in base['arms'].items() if k.startswith('astra-')},
            luna=value,original_panel=str(parent),luna_amendment=str(root)))
    return value


def verify_episode(root,row,repeat,config):
    """Read-only replay of every rejected attempt and committed transition."""
    directory=root/'episodes'/f'repeat-{repeat}'/row['environment_id']
    evaluated=json.loads((directory/'evaluation.private.json').read_text())
    ep,history,rejections,source=adopt_parent(root,row,repeat,config)
    count=0; invalid=0
    steps=sorted(directory.glob('decision-*'))
    for step in steps:
        assert step.name==f'decision-{len(history):03d}'
        obs=ep.observation(); chosen=None
        attempts=sorted(step.glob('attempt-*'))
        first=len(rejections)+1
        for number,attempt in enumerate(attempts,first):
            assert number<=3 and attempt.name==f'attempt-{number:02d}'
            public=public_input(obs,[],history,rejections=rejections)
            assert json.loads((attempt/'input.json').read_text())==public
            assert (attempt/'input.txt').read_text()==render_input(public)
            if (attempt/'test-response.json').exists():
                response=json.loads((attempt/'test-response.json').read_text())
            else:
                request=json.loads((attempt/'request.json').read_text())
                assert request['input']==public and request['input_text']==render_input(public)
                assert request['model']=='gpt-6-luna' and request['effort']=='high'
                response=codex.cached_result(attempt)
                assert codex.generated_calls(attempt/'rollout.jsonl')==response['calls']
                assert len(codex.generation_batches(attempt/'rollout.jsonl'))==1
            count+=1
            try:
                chosen=decision(response['calls'],obs)
            except InvalidToolCall as exc:
                rejected=rejection(number,response['calls'],exc,obs)
                assert json.loads((attempt/'invalid-action.json').read_text())==rejected
                rejections.append(rejected); invalid+=1
                chosen=None
            else:
                assert attempt==attempts[-1]
                transition=ep.step({'action':chosen['action']})
                record=json.loads((step/'transition.private.json').read_text())
                assert record==dict(attempt=number,input_sha256=fingerprint(public),
                    response_sha256=fingerprint(response),decision=chosen,transition=transition)
                history.append(dict(decision=len(history)+1,action=chosen['action'],rationale=chosen['rationale']))
                rejections=[]
        if chosen is None:
            assert len(rejections)==3 and step==steps[-1]
            assert not (step/'transition.private.json').exists()
    assert ep.evaluation()==evaluated['metrics']
    assert ep.observation()['terminated']==(evaluated['status']=='complete')
    if evaluated['status']=='protocol_failure': assert len(rejections)==3
    result=dict(status='PASS',new_attempts=count,invalid_attempts=invalid,
                assays=ep.evaluation()['query_count'],inference_calls=0)
    save(directory/'verification.private.json',result)
    return result


async def run(root):
    config=check(root); home=codex.require_isolation()
    rows=json.loads((root/'manifest.private.json').read_text())['environments']
    if (root/'abort.json').exists() or (root/'controller-hold.json').exists():
        raise RuntimeError('Run is held or aborted; no automatic resume')
    with (root/'runner.lock').open('a') as own, (Path(config['parent_root'])/'runner.lock').open('a') as parent_lock:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                fcntl.flock(parent_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:
                save(root/'summary.json',dict(status='waiting_for_original_luna_to_finish',new_model_calls=0))
                await asyncio.sleep(5)
        immutable(root/'launch.json',dict(codex_home=str(home),configuration_sha256=digest(root/'configuration.json'),concurrency=2))
        queue=asyncio.Queue()
        for repeat in range(1,config['repeats']+1):
            for row in rows.values(): queue.put_nowait((row,repeat))
        async def worker():
            while not queue.empty() and not (root/'abort.json').exists() and not (root/'controller-hold.json').exists():
                row,repeat=queue.get_nowait()
                try:
                    result=await episode(root,row,repeat,config)
                    if result['status'] in ('complete','protocol_failure'):
                        verify_episode(root,row,repeat,config)
                    print(json.dumps(dict(event='episode_finished',environment=row['environment_id'],repeat=repeat,status=result['status'])),flush=True)
                except Exception as exc:
                    failure=dict(kind='infrastructure_interruption',error_type=type(exc).__name__,message=str(exc),environment=row['environment_id'],repeat=repeat)
                    save(root/'episodes'/f'repeat-{repeat}'/row['environment_id']/'infrastructure-interruption.json',failure)
                    save(root/'controller-hold.json',failure)
                report(root,config,rows)
        tasks=[asyncio.create_task(worker()) for _ in range(2)]
        pending=set(tasks)
        while pending:
            _,pending=await asyncio.wait(pending,timeout=30)
            report(root,config,rows)
        await asyncio.gather(*tasks)
        print(json.dumps(report(root,config,rows)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','run','report'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--parent',type=Path)
    parser.add_argument('--audit',type=Path)
    parser.add_argument('--abort-scope',choices=['episode','luna','panel'])
    args=parser.parse_args(); root=args.output.resolve()
    if args.command=='prepare':
        if not all((args.parent,args.audit,args.abort_scope)): parser.error('prepare requires parent, audit and abort-scope')
        prepare(root,args.parent.resolve(),args.audit.resolve(),args.abort_scope)
    elif args.command=='run': asyncio.run(run(root))
    else:
        c=check(root); rows=json.loads((root/'manifest.private.json').read_text())['environments']
        print(json.dumps(report(root,c,rows)))
