"""Triplicate-only recovery of individually reviewed interrupted streams.

The frozen SSE transport is retained verbatim below except for selecting the
first attempt after a hashed, reviewed incomplete stream. Completed outputs
are never resampled. This adapter has no automatic approval of partial streams.
"""
from __future__ import annotations
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
from benchmark import digest,save
from frontier_qwen_stream import events,assemble,stream_payload


def recovery_attempts(root,request,prefix):
    marker=Path(str(prefix)+'.interruption-recovery.json')
    if not marker.exists():return set()
    from frontier_extension import QWEN,payload
    if request['model']!=QWEN:raise ValueError('Recovery is Qwen-only')
    review=json.loads(marker.read_text())
    if (review['version'],review['cause']) not in {
        ('reviewed-sleep-interruption-v1','local_clamshell_sleep'),
        ('reviewed-network-interruption-v1','incomplete_network_stream'),
        ('reviewed-process-interruption-v1','account_switch_and_runner_exit')}:
        raise ValueError('Unrecognized interruption review')
    attempts=set()
    for entry in review['interrupted_attempts']:
        i=entry['attempt'];stem=Path(str(prefix)+f'.attempt-{i}')
        if i in attempts:raise ValueError('Duplicate interrupted attempt')
        attempts.add(i)
        for suffix in ('receipt.json','sse','wire.json'):
            if digest(Path(str(stem)+'.'+suffix))!=entry['sha256'][suffix]:raise ValueError('Interrupted evidence changed')
        receipt=json.loads(Path(str(stem)+'.receipt.json').read_text())
        reported_timeout=receipt['status_code']==200 and receipt.get('transport_error')=='TimeoutError'
        operator_stop=receipt['status_code'] is None and receipt.get('operator_interrupted') is True and receipt.get('transport_error')=='OperatorInterruptedAfterSleep'
        process_absent=(receipt['status_code'] is None and receipt.get('process_absent') is True
                        and receipt.get('transport_error')=='RunnerProcessAbsent' and receipt.get('elapsed_seconds') is None)
        reviewed_eof=(receipt['status_code']==200 and receipt.get('transport_error') is None
                      and entry.get('interruption_kind')=='premature_eof_without_terminal_events')
        if not receipt['streaming'] or not (reported_timeout or operator_stop or reviewed_eof or process_absent):
            raise ValueError('No proven interrupted stream')
        if Path(str(stem)+'.raw.json').exists():raise ValueError('Assembled response must not be discarded')
        if json.loads(Path(str(stem)+'.wire.json').read_text())!=stream_payload(request,root/'runtime'):
            raise ValueError('Interrupted request differs')
        content=[]
        for value in events(Path(str(stem)+'.sse').read_text()):
            if value=='[DONE]':raise ValueError('Completed stream must not be resampled')
            chunk=json.loads(value)
            if chunk.get('model') and chunk['model']!=QWEN:raise ValueError('Interrupted stream used another model')
            if chunk.get('usage') or chunk.get('error'):raise ValueError('Terminal stream evidence needs separate review')
            if len(chunk.get('choices') or [])>1:raise ValueError('Multiple interrupted choices')
            for choice in chunk.get('choices') or []:
                delta=choice.get('delta') or {}
                if choice.get('finish_reason') or delta.get('tool_calls') or delta.get('function_call'):
                    raise ValueError('Terminal or tool evidence must not be skipped')
                content.append(delta.get('content') or '')
        try:json.loads(''.join(content))
        except json.JSONDecodeError:pass
        else:raise ValueError('Complete JSON answer must not be resampled')
    if not attempts:raise ValueError('Empty interruption review')
    return attempts


def recover_finished_stream(root,request,prefix):
    """Retain an observed final answer when process exit lost usage/DONE metadata."""
    from frontier_extension import QWEN,payload,normalize_qwen
    marker=Path(str(prefix)+'.finished-stream-recovery.json');review=json.loads(marker.read_text())
    if (review['version'],review['cause'])!=('reviewed-finished-stream-v1','account_switch_and_runner_exit'):
        raise ValueError('Unrecognized finished-stream review')
    rp=Path(str(prefix)+'.request.json')
    if digest(rp)!=review['request_sha256'] or json.loads(rp.read_text())!=request:raise ValueError('Reviewed request changed')
    if request['model']!=QWEN or json.loads(Path(str(prefix)+'.wire.json').read_text())!=payload(request,root/'runtime'):
        raise ValueError('Reviewed model or canonical request differs')
    i=review['attempt'];stem=str(prefix)+f'.attempt-{i}'
    for suffix in ('receipt.json','sse','wire.json'):
        if digest(Path(stem+'.'+suffix))!=review['sha256'][suffix]:raise ValueError('Reviewed final-answer evidence changed')
    receipt=json.loads(Path(stem+'.receipt.json').read_text())
    if receipt['status_code'] is not None or not receipt.get('process_absent') or receipt['elapsed_seconds'] is not None:
        raise ValueError('Unknown transport metadata must remain explicit')
    if json.loads(Path(stem+'.wire.json').read_text())!=stream_payload(request,root/'runtime'):raise ValueError('Reviewed wire differs')
    role=None;identity=None;content=[];reasoning=[];finish=None
    for value in events(Path(stem+'.sse').read_text()):
        if value=='[DONE]':raise ValueError('Ordinary completed stream must use standard replay')
        chunk=json.loads(value)
        if chunk.get('error') or chunk.get('usage'):raise ValueError('Unexpected terminal metadata in reviewed stream')
        if chunk.get('model'):
            if chunk['model']!=QWEN:raise ValueError('Wrong reviewed model')
            identity=chunk['model']
        choices=chunk.get('choices') or []
        if len(choices)>1:raise ValueError('Multiple reviewed choices')
        for choice in choices:
            if finish or choice.get('index',0)!=0:raise ValueError('Data after finish or wrong choice index')
            delta=choice.get('delta') or {}
            if delta.get('tool_calls') or delta.get('function_call'):raise ValueError('Unexpected tool call')
            if delta.get('role'):
                if role and role!=delta['role']:raise ValueError('Role changed')
                role=delta['role']
            for field,target in [('content',content),('reasoning_content',reasoning)]:
                text=delta.get(field)
                if text is not None:
                    if not isinstance(text,str):raise ValueError('Non-text output')
                    target.append(text)
            if delta.get('reasoning') and not delta.get('reasoning_content'):
                if not isinstance(delta['reasoning'],str):raise ValueError('Non-text reasoning')
                reasoning.append(delta['reasoning'])
            if choice.get('finish_reason'):finish=choice['finish_reason']
    if role!='assistant' or identity!=QWEN or finish!='stop':raise ValueError('No identified final answer')
    raw=dict(model=QWEN,choices=[dict(index=0,finish_reason=finish,message=dict(role=role,content=''.join(content),reasoning_content=''.join(reasoning)))],usage={})
    raw_path=Path(stem+'.raw.json')
    if raw_path.exists():
        if json.loads(raw_path.read_text())!=raw:raise ValueError('Reviewed assembly changed')
    else:save(raw_path,raw)
    normalized,_=normalize_qwen(raw)
    rec=dict(response=normalized,transport=dict(route='allen_school_free_llmproxy',requested_model=QWEN,
        requested_effort='native',returned_model=QWEN,tool_events=0,attempt=i,streaming=True,
        elapsed_seconds=None,finish_reason=finish,raw_sha256=digest(raw_path),sse_sha256=digest(Path(stem+'.sse')),
        reasoning_characters=len(raw['choices'][0]['message']['reasoning_content']),
        reviewed_finished_stream=True,usage_reported=False,http_status_observed=False,done_observed=False))
    response_path=Path(str(prefix)+'.response.json')
    if response_path.exists():
        if json.loads(response_path.read_text())!=rec:raise ValueError('Reviewed normalized answer changed')
    else:save(response_path,rec)
    return rec


def call(root,request,prefix):
    from frontier_extension import QWEN,ENDPOINT,key,payload,normalize_qwen,InfrastructureError,ModelFailure
    if Path(str(prefix)+'.finished-stream-recovery.json').exists():return recover_finished_stream(root,request,prefix)
    legacy=Path(str(prefix)+'.wire.json');expected=payload(request,root/'runtime')
    if legacy.exists():
        if json.loads(legacy.read_text())!=expected:raise ValueError('Canonical Qwen payload changed')
    else:save(legacy,expected)
    response_path=Path(str(prefix)+'.response.json')
    if response_path.exists():return json.loads(response_path.read_text())
    # Replay all recorded attempts before sending anything. Original nonstreaming
    # failures use indices 0..2; streaming attempts continue after those indices.
    receipts=list(prefix.parent.glob(prefix.name+'.attempt-*.receipt.json'))
    attempts={int(p.name.split('.attempt-')[1].split('.')[0]):p for p in receipts}
    streaming=[i for i,p in attempts.items() if json.loads(p.read_text()).get('streaming')]
    interrupted=recovery_attempts(root,request,prefix)
    first=min(streaming) if streaming else max(attempts,default=-1)+1
    if interrupted:
        first=max(interrupted)+1
    for i,p in attempts.items():
        receipt=json.loads(p.read_text());raw_path=Path(str(p).replace('.receipt.json','.raw.json'))
        if raw_path.exists() and digest(raw_path)!=receipt.get('raw_sha256'):raise ValueError('Earlier response changed')
        if i<first and receipt['status_code']==200 and i not in interrupted:
            raise InfrastructureError('Unnormalized completed legacy response; do not resample')
    for attempt in range(first,first+3):
        stem=Path(str(prefix)+f'.attempt-{attempt}');receipt_path=Path(str(stem)+'.receipt.json')
        wire=Path(str(stem)+'.wire.json');sse=Path(str(stem)+'.sse');raw_path=Path(str(stem)+'.raw.json')
        expected=stream_payload(request,root/'runtime')
        if wire.exists():
            if json.loads(wire.read_text())!=expected:raise ValueError('Streaming wire payload changed')
        else:save(wire,expected)
        if receipt_path.exists():receipt=json.loads(receipt_path.read_text())
        else:
            if raw_path.exists() or sse.exists():raise InfrastructureError('Unreceipted stream; inspect before resuming')
            secret=key();start=time.monotonic();first_chunk=None;request_id=None;status=0;body=None;error=None
            req=urllib.request.Request(ENDPOINT,data=json.dumps(expected,ensure_ascii=False).encode(),
                headers={'Authorization':'Bearer '+secret,'Content-Type':'application/json','Accept':'text/event-stream'})
            try:
                with urllib.request.urlopen(req,timeout=600) as response:
                    status=response.status;request_id=response.headers.get('x-request-id')
                    with sse.open('w') as output:
                        for line in response:
                            text=line.decode().replace(secret,'[redacted]')
                            if first_chunk is None:first_chunk=time.monotonic()-start
                            output.write(text);output.flush()
            except urllib.error.HTTPError as exc:
                body=exc.read().decode(errors='replace').replace(secret,'[redacted]');status=exc.code
                request_id=exc.headers.get('x-request-id')
            except (urllib.error.URLError,TimeoutError,OSError) as exc:
                error=type(exc).__name__
            receipt=dict(status_code=status,attempt=attempt,streaming=True,elapsed_seconds=time.monotonic()-start,
                         first_chunk_seconds=first_chunk,request_id=request_id,wire_sha256=digest(wire),transport_error=error)
            if sse.exists():receipt['sse_sha256']=digest(sse)
            if body is not None:
                raw_path.write_text(body);receipt['raw_sha256']=digest(raw_path)
            save(receipt_path,receipt)
        if receipt['status_code']!=200:
            body=raw_path.read_text().lower() if raw_path.exists() else ''
            if receipt['status_code'] in (400,403) and any(s in body for s in ('content_filter','usage policy','safety policy')):
                raise ModelFailure('Provider policy rejection','provider_rejection')
            if receipt['status_code'] in (0,429,500,502,503,504) and attempt<first+2:
                time.sleep(5*(attempt-first+1));continue
            raise InfrastructureError('Qwen streaming transport failure: HTTP '+str(receipt['status_code']))
        # Preserve partial HTTP-200 streams as infrastructure failures rather
        # than automatically resampling a possibly completed model answer.
        if not sse.exists() or digest(sse)!=receipt.get('sse_sha256'):raise ValueError('Raw stream changed')
        raw=assemble(sse.read_text(),QWEN)
        if raw_path.exists():
            if json.loads(raw_path.read_text())!=raw:raise ValueError('Assembled response changed')
        else:save(raw_path,raw)
        receipt['raw_sha256']=digest(raw_path);save(receipt_path,receipt)
        normalized,finish=normalize_qwen(raw)
        record=dict(response=normalized,transport=dict(route='allen_school_free_llmproxy',requested_model=QWEN,
            requested_effort='native',returned_model=QWEN,tool_events=0,attempt=attempt,streaming=True,
            elapsed_seconds=receipt['elapsed_seconds'],finish_reason=finish,raw_sha256=digest(raw_path),
            sse_sha256=digest(sse),reasoning_characters=len(raw['choices'][0]['message']['reasoning_content'])))
        save(response_path,record);return record
    raise InfrastructureError('Qwen streaming attempts exhausted')
