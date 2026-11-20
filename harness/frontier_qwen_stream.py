"""Auditable SSE transport for the frozen free-Qwen benchmark requests.

Only transport framing changes: prompts, sampling and output cap are identical.
Legacy responses and failed attempts remain immutable. A completed answer is
never requested again. The raw SSE, assembled response, request and receipt are
all retained, and replay reconstructs the response from the SSE bytes.
"""
from __future__ import annotations
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

from benchmark import digest,save


def events(text):
    data=[]
    for line in text.splitlines()+['']:
        if not line:
            if data:yield '\n'.join(data);data=[]
        elif line.startswith('data:'):data.append(line[5:].lstrip(' '))


def assemble(text,model):
    from frontier_extension import InfrastructureError
    role=None;content=[];reasoning=[];usage=None;finish=None;done=False;identity=None
    for value in events(text):
        if done:raise InfrastructureError('Data after SSE completion')
        if value=='[DONE]':done=True;continue
        chunk=json.loads(value)
        if chunk.get('error'):raise InfrastructureError('Provider error in SSE stream')
        if chunk.get('model'):
            if chunk['model']!=model:raise InfrastructureError('Proxy streamed a different model')
            identity=chunk['model']
        if chunk.get('usage'):usage=chunk['usage']
        choices=chunk.get('choices') or []
        if len(choices)>1:raise InfrastructureError('Multiple streamed choices')
        for choice in choices:
            if choice.get('index',0)!=0:raise InfrastructureError('Unexpected streamed choice index')
            delta=choice.get('delta') or {}
            if delta.get('tool_calls') or delta.get('function_call'):raise InfrastructureError('Unexpected streamed tool call')
            if delta.get('role'):
                if role and role!=delta['role']:raise InfrastructureError('Stream role changed')
                role=delta['role']
            for field,target in [('content',content),('reasoning_content',reasoning)]:
                value=delta.get(field)
                if value is not None:
                    if not isinstance(value,str):raise InfrastructureError('Non-text streamed output')
                    target.append(value)
            if delta.get('reasoning') and not delta.get('reasoning_content'):
                if not isinstance(delta['reasoning'],str):raise InfrastructureError('Non-text streamed reasoning')
                reasoning.append(delta['reasoning'])
            if choice.get('finish_reason'):
                if finish:raise InfrastructureError('Repeated finish reason')
                finish=choice['finish_reason']
    if not done or not finish or identity!=model or role!='assistant':
        raise InfrastructureError('Incomplete or unidentified SSE response; preserved for inspection')
    if not usage or 'prompt_tokens' not in usage or 'completion_tokens' not in usage:
        raise InfrastructureError('Completed stream missing usage; preserved without resampling')
    return dict(model=model,choices=[dict(index=0,finish_reason=finish,message=dict(role=role,
        content=''.join(content),reasoning_content=''.join(reasoning)))],usage=usage)


def stream_payload(request,runtime):
    from frontier_extension import payload
    value=payload(request,runtime)
    value.update(stream=True,stream_options={'include_usage':True})
    return value


def audit(root,prefix,request,record):
    from frontier_extension import QWEN
    t=record['transport'];stem=Path(str(prefix)+f".attempt-{t['attempt']}")
    receipt=json.loads(Path(str(stem)+'.receipt.json').read_text())
    wire=Path(str(stem)+'.wire.json');sse=Path(str(stem)+'.sse');raw=Path(str(stem)+'.raw.json')
    if json.loads(wire.read_text())!=stream_payload(request,root/'runtime') or digest(wire)!=receipt['wire_sha256']:
        raise ValueError('Stream request changed')
    if digest(sse)!=receipt['sse_sha256'] or t['sse_sha256']!=receipt['sse_sha256']:
        raise ValueError('Stream bytes changed')
    if assemble(sse.read_text(),QWEN)!=json.loads(raw.read_text()):raise ValueError('Stream assembly changed')


def call(root,request,prefix):
    from frontier_extension import QWEN,ENDPOINT,key,payload,normalize_qwen,InfrastructureError,ModelFailure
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
    first=min(streaming) if streaming else max(attempts,default=-1)+1
    for i,p in attempts.items():
        receipt=json.loads(p.read_text());raw_path=Path(str(p).replace('.receipt.json','.raw.json'))
        if raw_path.exists() and digest(raw_path)!=receipt.get('raw_sha256'):raise ValueError('Earlier response changed')
        if i<first and receipt['status_code']==200:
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
