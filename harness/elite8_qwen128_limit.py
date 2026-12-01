"""Proposed output-limit adjudication; writes require explicit recorded user approval.

Raw evidence and the frozen inference implementation are never changed.
This module performs no inference or transport retries.
"""
import json
from pathlib import Path
from benchmark import digest
from elite8_run import ARMS,history_row
from gap95_protocol import GapEpisode,public
from gap95_run import immutable
import elite8_qwen128 as qwen
import elite8_codex_qwen128 as codex

VERSION='elite8-qwen128-complete-output-limit-adjudication-v1'


def inspect_limit(run, folder):
    row=json.loads((run/'manifest.private.json').read_text())['environments'][folder.name]
    arm=folder.parent.parent.name;rep=int(folder.parent.name.split('-')[1])
    if arm!='qwen-native':raise ValueError('Only the authorized Qwen condition is covered')
    unfinished=[p for p in folder.glob('cycle-*/*/attempt-*') if (p/'started.json').exists() and not (p/'response.json').exists()]
    if len(unfinished)!=1:raise ValueError('Expected one unfinished stage')
    failed=unfinished[0];request=json.loads((failed/'request.json').read_text())
    original=json.loads((failed/'sdk-wire-request.json').read_text())
    forwarded=json.loads((failed/'upstream-wire-request.json').read_text())
    if forwarded!=codex.transform(original,request['input'],qwen.MODEL,'high'):
        raise ValueError('Wire contract drift')
    wire=json.loads((failed/'qwen-wire-request.json').read_text())
    if wire!=qwen.payload(forwarded):raise ValueError('Qwen payload drift')
    text=(failed/'qwen-upstream.sse').read_text();events=[];done=False
    for line in text.splitlines():
        if not line.startswith('data:'):continue
        if done:raise ValueError('Data after DONE')
        value=line[5:].strip()
        if value=='[DONE]':done=True;continue
        event=json.loads(value)
        if event.get('error') or event.get('model',qwen.MODEL)!=qwen.MODEL:
            raise ValueError('Upstream error or model change')
        events.append(event)
    finishes=[c['finish_reason'] for e in events for c in e.get('choices') or [] if c.get('finish_reason')]
    usages=[e['usage'] for e in events if e.get('usage')]
    if not done or finishes!=['length'] or len(usages)!=1:
        raise ValueError('Not a complete output-limit finish')
    usage=usages[0]
    if usage['completion_tokens']!=wire['max_tokens'] or wire['max_tokens']!=131072:
        raise ValueError('Not the configured 131,072-token limit')
    ep=GapEpisode(row);history=[]
    for p in sorted(folder.glob('cycle-*/transition.private.json')):
        t=json.loads(p.read_text());b,s=t['branch'],t['selected']
        if int(p.parent.name.split('-')[1])!=ep.engine.query_count:raise ValueError('Noncontiguous assay history')
        actual=ep.assay(b['branch_compound_id'],b['exact_jumps'],s['compound_id'])
        if actual!=t['transition']:raise ValueError('Transition replay differs')
        history.append(history_row(b,s))
    cycle=int(failed.parent.parent.name.split('-')[1]);stage=failed.parent.name
    if ep.engine.query_count!=cycle or ep.termination_reason is not None:
        raise ValueError('Failure did not occur at the live decision boundary')
    branch=None
    if stage=='selection':
        choices=sorted((failed.parent.parent/'branch').glob('attempt-*/decision.json'))
        if len(choices)!=1:raise ValueError('Missing committed branch')
        branch=json.loads(choices[0].read_text())
    feedback=[json.loads(p.read_text()) for p in sorted(failed.parent.glob('attempt-*/rejection.json'))]
    if request['input']!=public(ep,history,branch,feedback or None):raise ValueError('Failed input differs from replayed state')
    records=[]
    for p in sorted(folder.glob('cycle-*/*/attempt-*/response.json')):
        response=json.loads(p.read_text())
        records.append(dict(cycle=int(p.parent.parent.parent.name.split('-')[1]),stage=p.parent.parent.name,
                            attempt=int(p.parent.name.split('-')[1]),**response['token_usage']['last']))
    last=dict(cacheWriteInputTokens=0,inputTokens=usage['prompt_tokens'],outputTokens=usage['completion_tokens'],
        totalTokens=usage['total_tokens'],cachedInputTokens=(usage.get('prompt_tokens_details') or {}).get('cached_tokens',0),
        reasoningOutputTokens=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens',0))
    records.append(dict(cycle=cycle,stage=stage,attempt=int(failed.name.split('-')[1]),
                        usage_source='completed raw Qwen output-limit response',**last))
    result=dict(status='protocol_failure',failure='model_output_token_limit',terminal_cause='output_token_limit',environment_id=row['environment_id'],
        arm=arm,model=qwen.MODEL,effort='high',repeat=rep,metrics=ep.metrics(),history=history,usages=records)
    result['pass']=result['metrics']['pass_at_5pct']
    evidence=dict(version=VERSION,failed_stage=str(failed),inference_calls=0,model_call_resampled=False,
        source_sha256=digest(__file__),evidence={p.name:digest(p) for p in failed.iterdir() if p.is_file()},
        output_token_limit=131072,finish_reason='length',committed_assays=ep.engine.query_count,
        elite_recovery_preserved=result['pass'])
    return result,evidence


def adjudicate(run,folder):
    approval_path=run/'output-limit-policy-approved.json'
    if not approval_path.exists():raise ValueError('User protocol choice is still pending')
    approval=json.loads(approval_path.read_text())
    if approval.get('version')!=VERSION or approval.get('decision')!='count_as_failed_rollout':
        raise ValueError('No matching user approval')
    result,evidence=inspect_limit(run,folder)
    evidence['approval_sha256']=digest(approval_path)
    immutable(folder/'output-limit-adjudication.json',evidence)
    immutable(folder/'evaluation.private.json',result)
    return result
