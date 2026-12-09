"""Audited automatic-cache layout with the full one-hop public observation."""
import copy
import hashlib
import json
from pathlib import Path
from environment import SYSTEM as ENV_SYSTEM,INSTRUCTIONS,canonical,digest,save
REPO=Path(__file__).resolve().parents[4]
SYSTEM=ENV_SYSTEM+'\n\n'+INSTRUCTIONS
MODEL,EFFORT='gpt-6-astra','high'


def parts(value):
    out=[canonical(dict(record='assay_context',assay_context=value['assay_context'],
        environment_compounds=value['environment_compounds']))+'\n']
    for index,measurement in enumerate(value['assay_history']):
        record=dict(record='acquired_assay',assay_index=index,**measurement)
        if index:record['prior_decision_rationale']=value['prior_decisions'][index-1]['rationale']
        out.append(canonical(record)+'\n')
    state=dict(record='current_state',available_choices=value['available_choices'],stage=value['stage'],
        stage_instructions=value['stage_instructions'],
        total_measurements_allowed=value['total_measurements_allowed'],measurements_used=value['measurements_used'],
        measurements_remaining=value['measurements_remaining'])
    if value.get('correction_feedback'):state['correction_feedback']=value['correction_feedback']
    out.append(json.dumps(state,ensure_ascii=False,separators=(',',':'),allow_nan=False))
    return out


def render(value):return ''.join(parts(value))


def cache_key(value):
    public=dict(protocol='astra-frontier-cache-v1',model=MODEL,effort=EFFORT,
        assay_context=value['assay_context'],nodes=value['environment_compounds'],start=value['assay_history'][0])
    return hashlib.sha256(canonical(public).encode()).hexdigest()


def forward_wire(body,value):
    """Validate the original SDK request before changing only cache layout/routing."""
    if body.get('model')!=MODEL or body.get('reasoning',{}).get('effort')!=EFFORT:
        raise ValueError('Exact Astra high model/effort required')
    if body.get('tools') or body.get('previous_response_id'):raise ValueError('Unexpected tools or continuation')
    messages=[m for m in body['input'] if m.get('type')=='message']
    count=sum(m.get('role')=='developer' for m in messages)
    expected=[dict(type='message',role='developer',content=[dict(type='input_text',text=SYSTEM)]) for _ in range(count)]
    expected.append(dict(type='message',role='user',content=[dict(type='input_text',text=render(value))]))
    if count not in (1,2) or [(m.get('role'),m.get('content')) for m in messages]!=[(m['role'],m['content']) for m in expected]:
        raise ValueError('Inherited instructions or altered public observation')
    extras=[m for m in body['input'] if m.get('type')!='message']
    if any(m!=dict(type='configuration_update',reasoning=dict(effort=EFFORT)) for m in extras):
        raise ValueError('Unexpected hidden reasoning or runtime context')
    result=copy.deepcopy(body);chunks=parts(value)
    # Fresh self-contained requests do not refer to stored message IDs.
    for item in result['input']:item.pop('id',None)
    position=next(i for i,m in enumerate(result['input']) if m.get('role')=='user')
    result['input'][position:position+1]=[dict(type='message',role='developer' if i==len(chunks)-1 else 'user',
        content=[dict(type='input_text',text=chunk)]) for i,chunk in enumerate(chunks)]
    result['prompt_cache_key']=cache_key(value)
    assert ''.join(m['content'][0]['text'] for m in result['input'][position:position+len(chunks)])==render(value)
    return result
