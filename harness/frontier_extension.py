"""Append Astra/Qwen conditions to the frozen benchmark without altering it."""
from __future__ import annotations
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback
import urllib.error
import urllib.request

from benchmark import digest,save
from frontier_benchmark import create_episode,step_request
import frontier_codex as codex
from frontier_protocol import decision_record,BUDGET,ASSAY_COST,VERSION
from run import load_manifest

HERE=Path(__file__).resolve().parent
QWEN='internal/Qwen3.6-35B-A3B'
ASTRA='gpt-6-astra'
ENDPOINT='https://llmproxy.cs.washington.edu/v1/chat/completions'
ARMS=[('astra-high',ASTRA,'high'),('qwen-thinking',QWEN,'native')]
OUTPUT_CAP=16384
# Only this process's allowlist is extended; the frozen transport source stays intact.
codex.MODELS=(*codex.MODELS,ASTRA)


class InfrastructureError(RuntimeError):
    pass


class ModelFailure(RuntimeError):
    def __init__(self,message,kind='invalid_model_output'):
        super().__init__(message);self.kind=kind


def key():
    value=os.environ.get('LLMPROXY_API_KEY','').strip()
    if not value:value=(HERE.parent/'llmproxy-key').read_text().strip()
    if not value or '\n' in value or '\r' in value:raise InfrastructureError('Missing or malformed proxy credential')
    return value


def payload(request,runtime):
    if request['model']!=QWEN or request['tools'] or request['tool_choice']!='none':
        raise ValueError('Unexpected Qwen request identity or tools')
    prompt=request['instructions']+'\n\nPublic episode context:\n'+json.dumps(request['input'],ensure_ascii=False)
    return dict(model=QWEN,messages=[dict(role='system',content=(runtime/'instructions.txt').read_text()),
                dict(role='user',content=prompt)],max_tokens=OUTPUT_CAP,temperature=.6,stream=False,tools=[],tool_choice='none',
                response_format=dict(type='json_schema',json_schema=dict(name='compound_selection',strict=True,schema=request['text']['format']['schema'])))


def normalize_qwen(raw):
    if raw.get('model')!=QWEN:raise InfrastructureError('Proxy returned a different model')
    choices=raw.get('choices',[])
    if len(choices)!=1:raise ModelFailure('Expected exactly one response choice')
    choice=choices[0];message=choice.get('message',{})
    if message.get('tool_calls') or message.get('function_call'):raise ModelFailure('Unexpected tool call')
    if message.get('role')!='assistant':raise ModelFailure('Unexpected response role')
    finish=choice.get('finish_reason')
    text=message.get('content')
    if not isinstance(text,str):text=''
    u=raw.get('usage') or {}
    usage={out:u[src] for out,src in [('input_tokens','prompt_tokens'),('output_tokens','completion_tokens')] if src in u}
    details=u.get('completion_tokens_details') or {}
    if 'reasoning_tokens' in details:usage['reasoning_output_tokens']=details['reasoning_tokens']
    if 'cached_tokens' in (u.get('prompt_tokens_details') or {}):usage['cached_input_tokens']=u['prompt_tokens_details']['cached_tokens']
    return dict(status='completed' if finish=='stop' else 'incomplete',model=raw['model'],usage=usage,
                output=[dict(type='message',role='assistant',content=[dict(type='output_text',text=text)])]),finish


def qwen_call(root,request,prefix):
    if (root/'transport-amendment.json').exists():
        from frontier_qwen_stream import call as stream_call
        return stream_call(root,request,prefix)
    expected=payload(request,root/'runtime');p=Path(str(prefix)+'.wire.json')
    if p.exists():
        if json.loads(p.read_text())!=expected:raise ValueError('Qwen wire payload changed')
    else:save(p,expected)
    response_path=Path(str(prefix)+'.response.json')
    if response_path.exists():return json.loads(response_path.read_text())
    for attempt in range(3):
        stem=Path(str(prefix)+f'.attempt-{attempt}')
        receipt_path=Path(str(stem)+'.receipt.json');raw_path=Path(str(stem)+'.raw.json')
        if receipt_path.exists():
            receipt=json.loads(receipt_path.read_text())
        else:
            if raw_path.exists():raise InfrastructureError('Unresolved response without a receipt; inspect before resume')
            secret=key();start=time.monotonic()
            req=urllib.request.Request(ENDPOINT,data=json.dumps(expected,ensure_ascii=False).encode(),
                headers={'Authorization':'Bearer '+secret,'Content-Type':'application/json'})
            try:
                with urllib.request.urlopen(req,timeout=600) as response:
                    body=response.read().decode();status=response.status
                    request_id=response.headers.get('x-request-id')
            except urllib.error.HTTPError as exc:
                body=exc.read().decode(errors='replace');status=exc.code;request_id=exc.headers.get('x-request-id')
            except (urllib.error.URLError,TimeoutError,OSError) as exc:
                body=json.dumps({'transport_error':type(exc).__name__});status=0;request_id=None
            body=body.replace(secret,'[redacted]')
            raw_path.write_text(body)
            receipt=dict(status_code=status,attempt=attempt,elapsed_seconds=time.monotonic()-start,
                         request_id=request_id,raw_sha256=digest(raw_path))
            save(receipt_path,receipt)
        if digest(raw_path)!=receipt['raw_sha256']:raise ValueError('Raw Qwen response changed')
        if receipt['status_code']!=200:
            body=raw_path.read_text().lower()
            if receipt['status_code'] in (400,403) and any(s in body for s in ('content_filter','usage policy','safety policy')):
                raise ModelFailure('Provider policy rejection','provider_rejection')
            if receipt['status_code'] in (0,429,500,502,503,504) and attempt<2:
                time.sleep(5*(attempt+1));continue
            raise InfrastructureError('Qwen transport failure: HTTP '+str(receipt['status_code']))
        raw=json.loads(raw_path.read_text())
        normalized,finish=normalize_qwen(raw)
        rec=dict(response=normalized,transport=dict(route='allen_school_free_llmproxy',requested_model=QWEN,
             requested_effort='native',returned_model=raw['model'],tool_events=0,attempt=attempt,
             elapsed_seconds=receipt['elapsed_seconds'],finish_reason=finish,raw_sha256=digest(raw_path),
             reasoning_characters=len(raw['choices'][0]['message'].get('reasoning_content') or '')))
        save(response_path,rec)
        return rec
    raise InfrastructureError('Qwen transport attempts exhausted')


def call(root,request,prefix):
    if request['model']==QWEN:return qwen_call(root,request,prefix)
    if request['model']!=ASTRA:raise ValueError('Unknown extension model')
    try:return codex.call(root/'runtime',request,prefix)
    except ValueError:
        from frontier_report import provider_rejection
        # The original classifier requires a retained runner error marker.
        marker=prefix.parent/'error.txt'
        marker.write_text(traceback.format_exc())
        if provider_rejection(prefix.parent):raise ModelFailure('Provider policy rejection','provider_rejection') from None
        raise


def episode_result(root,row,arm,model,effort):
    path=root/'runs'/arm/row['environment_id'];path.mkdir(parents=True,exist_ok=True)
    ep=create_episode(row);failure=None
    while not ep.observation()['terminated']:
        if (root/'PAUSE_REQUESTED').exists() or (root/('PAUSE-'+arm)).exists():
            return dict(status='paused',arm=arm,environment=row['environment_id'])
        index=ep.observation()['query_count'];prefix=path/f'step-{index:03d}'
        request=step_request(ep.observation(),model,effort)
        p=Path(str(prefix)+'.request.json')
        if p.exists():
            if json.loads(p.read_text())!=request:raise ValueError('Prompt changed during replay')
        else:save(p,request)
        failure_path=Path(str(prefix)+'.failure.json')
        if failure_path.exists():failure=json.loads(failure_path.read_text());break
        try:rec=call(root,request,prefix)
        except ModelFailure as exc:
            failure=dict(kind=exc.kind,message=str(exc),decision_index=index)
            save(failure_path,failure);break
        try:decision=decision_record(rec['response'],ep.observation())
        except (ValueError,json.JSONDecodeError) as exc:
            failure=dict(kind='output_limit' if rec['transport'].get('finish_reason')=='length' else 'invalid_model_output',
                         message=str(exc),decision_index=index,response_sha256=digest(Path(str(prefix)+'.response.json')))
            save(failure_path,failure);break
        obs=ep.observation();action={'action':decision['action']};transition=ep.step(action)
        record=dict(decision_index=index,query_count_before=index,query_count_after=transition['observation']['query_count'],
                    observation=obs,action=action,rationale=decision['rationale'],transition=transition,
                    response_sha256=digest(Path(str(prefix)+'.response.json')))
        p=Path(str(prefix)+'.transition.json')
        if p.exists():
            if json.loads(p.read_text())!=record:raise ValueError('Transition changed during replay')
        else:save(p,record)
        save(path/'state.private.json',dict(episode=ep.state(),status='running',updated_at_unix=time.time()))
    result=dict(status='model_failure' if failure else 'complete',arm=arm,model=model,effort=effort,
                environment=row['environment_id'],provenance_group=row['provenance_group'],
                metrics=ep.evaluation(),failure=failure,external_terminal=bool(failure))
    dest=path/'evaluation.private.json'
    if dest.exists() and json.loads(dest.read_text())!=result:raise ValueError('Final evaluation changed')
    save(dest,result)
    save(path/'state.private.json',dict(episode=ep.state(),status=result['status'],updated_at_unix=time.time()))
    return result


def configuration(root,base):
    manifest=load_manifest(root/'manifest.private.json')
    if digest(root/'manifest.private.json')!=digest(base/'manifest.private.json'):raise ValueError('Extension panel differs')
    audit=json.loads((root/'runtime/isolation-audit.json').read_text())
    if audit['runtime']!=codex.identity(root/'runtime') or len(audit['arms'])!=1 or audit['arms'][0]['model']!=ASTRA or audit['arms'][0]['offered_tool_count']:
        raise ValueError('Astra serialization audit is stale')
    proc=subprocess.run([codex.executable(root/'runtime'),'login','status'],capture_output=True,text=True,env=codex.clean_env())
    if proc.returncode or 'Logged in using ChatGPT' not in proc.stdout+proc.stderr:raise InfrastructureError('Codex ChatGPT sign-in required')
    free=json.loads((root/'preflight/model-info.json').read_text())
    if not free or any(v['model']!=QWEN or v['info'].get('input_cost_per_token')!=0 or v['info'].get('output_cost_per_token')!=0 for v in free):
        raise ValueError('Free Qwen route not verified')
    files=['frontier_extension.py','frontier_extension_report.py','frontier_extension_execute.py','frontier_qwen_stream.py','frontier_replay_portable.py','frontier_report.py','frontier_protocol.py','frontier_benchmark.py','frontier_codex.py','benchmark.py','codex_client.py','menu.py','run.py','context.py']
    return dict(version='frontier100-extension-v1',base_root=str(base),base_results_sha256=digest(base/'results.json'),
        base_per_environment_sha256=digest(base/'per_environment.csv'),base_final_audit_sha256=digest(base/'final-audit.json'),
        manifest_sha256=digest(root/'manifest.private.json'),protocol=VERSION,budget=BUDGET,assay_cost=ASSAY_COST,
        arms=[dict(arm=a,model=m,effort=e) for a,m,e in ARMS],runtime=audit['runtime'],
        qwen=dict(model=QWEN,endpoint=ENDPOINT,max_output_tokens=OUTPUT_CAP,temperature=.6,thinking='server-native default; no enable_thinking override',
                  response_format='strict JSON schema',input_cost_per_token=0,output_cost_per_token=0,pricing_evidence_sha256=digest(root/'preflight/model-info.json')),
        memory='Fresh public state only; acquired measurements, current menu, remaining budget/cost. No previous reasoning or rationales replayed.',
        failures='Provider rejection or completed invalid/truncated model output ends at earned reward without an extra assay or fabricated STOP. Infrastructure failures pause the arm; successful answers are never resampled.',
        transport_amendment_sha256=digest(root/'transport-amendment.json') if (root/'transport-amendment.json').exists() else None,
        comparison='Extension to the completed six-arm experiment. Paired bootstrap over the same 100 groups; six Qwen and six Astra comparisons plus Qwen/Astra form a 13-comparison extension family.',
        code_sha256={p:digest(HERE/p) for p in files})


def run(root,base,astra_workers=16,qwen_workers=8,limit=None):
    root=Path(root).resolve();base=Path(base).resolve()
    with (root/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=configuration(root,base);p=root/'benchmark.json'
        if p.exists() and json.loads(p.read_text())!=cfg:raise ValueError('Frozen extension configuration changed')
        save(p,cfg)
        save(root/'runner.json',dict(pid=os.getpid(),astra_workers=astra_workers,qwen_workers=qwen_workers,started_at_unix=time.time(),limit=limit))
        manifest=load_manifest(root/'manifest.private.json')
        jobs=[(row,a,m,e) for row in manifest['environments'].values() for a,m,e in ARMS]
        jobs.sort(key=lambda j:hashlib.sha256(('extension:20261109:'+j[0]['environment_id']+':'+j[1]).encode()).hexdigest())
        if limit is not None:jobs=jobs[:limit]
        counts={a:dict(complete=0,model_failure=0,paused=0,infrastructure_error=0) for a,_,_ in ARMS};errors=[]
        started=time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=astra_workers) as ap,concurrent.futures.ThreadPoolExecutor(max_workers=qwen_workers) as qp:
            futures={(ap if a=='astra-high' else qp).submit(episode_result,root,row,a,m,e):(a,row['environment_id']) for row,a,m,e in jobs}
            for future in concurrent.futures.as_completed(futures):
                arm,name=futures[future]
                try:result=future.result();counts[arm][result['status']]+=1
                except Exception as exc:
                    counts[arm]['infrastructure_error']+=1
                    (root/('PAUSE-'+arm)).write_text('Stopped after an unaccounted error; inspect before resume.\n')
                    errors.append(dict(arm=arm,environment=name,error=str(exc)))
                    (root/'runs'/arm/name/'error.txt').write_text(traceback.format_exc())
                value=dict(expected=len(jobs),by_arm=counts,accounted=sum(v['complete']+v['model_failure'] for v in counts.values()),
                           errors=errors,started_at_unix=started,updated_at_unix=time.time())
                save(root/'progress.json',value);print(json.dumps(value),flush=True)
        value['status']='complete' if value['accounted']==len(jobs) and not errors else 'incomplete'
        save(root/'completion.json',value)
        if value['status']!='complete':raise InfrastructureError('Extension remains incomplete; retained for diagnosis')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--base',type=Path,required=True)
    p.add_argument('--astra-workers',type=int,default=16);p.add_argument('--qwen-workers',type=int,default=8);p.add_argument('--limit',type=int)
    a=p.parse_args();run(a.root,a.base,a.astra_workers,a.qwen_workers,a.limit)
