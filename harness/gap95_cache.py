"""Stable public task/history prefix with changing evaluator state last."""
import copy
import uuid
from gap95_protocol import VERSION,POLICY_INSTRUCTIONS,canonical,render_input,pieces,tools


def cache_key(public,model,effort):
    return str(uuid.uuid5(uuid.NAMESPACE_URL,canonical(dict(version=VERSION,model=model,
        effort=effort,stage=public['stage'],task=public['original_prompt'],start=public['assay_history'][0]))))


def transform(body,public,model,effort):
    if body.get('model')!=model or body.get('reasoning',{}).get('effort')!=effort:raise ValueError('Model/effort mismatch')
    if body.get('previous_response_id') or body.get('tools'):raise ValueError('Unexpected continuation/tools')
    messages=[x for x in body['input'] if x.get('type')=='message']
    updates=[x for x in body['input'] if x.get('type')=='configuration_update']
    if updates and updates!=[dict(type='configuration_update',reasoning=dict(effort=effort))]:raise ValueError('Configuration drift')
    if len(body['input'])!=3+len(updates) or len(messages)!=2:raise ValueError('Unexpected inherited context')
    developers=[x for x in messages if x.get('role')=='developer'];users=[x for x in messages if x.get('role')=='user']
    if len(developers)!=1 or developers[0]['content']!=[dict(type='input_text',text=POLICY_INSTRUCTIONS)]:raise ValueError('Inherited developer instructions')
    if len(users)!=1 or users[0]['content']!=[dict(type='input_text',text=render_input(public))]:raise ValueError('Public state mismatch')
    ns=[x for x in body['input'] if x.get('type')=='additional_tools']
    if len(ns)!=1 or len(ns[0]['tools'])!=1 or ns[0]['tools'][0]['name']!='medchem':raise ValueError('Unexpected tool namespace')
    actual=ns[0]['tools'][0]['tools']
    expected=[]
    for tool in tools(public['stage']):
        schema=copy.deepcopy(tool['inputSchema'])
        # SDK 0.168.0 converts inputSchema to parameters and strips maxLength;
        # the evaluator still enforces the stated length/word limits.
        schema['properties']['rationale'].pop('maxLength',None)
        expected.append(dict(type='function',name=tool['name'],description=tool['description'],
                             strict=False,parameters=schema))
    if actual!=expected:raise ValueError('Tool schema mismatch')
    result=copy.deepcopy(body)
    for x in result['input']:x.pop('id',None)
    result['prompt_cache_key']=cache_key(public,model,effort)
    user=next(x for x in result['input'] if x.get('role')=='user');position=result['input'].index(user)
    blocks=pieces(public)
    result['input'][position:position+1]=[dict(type='message',role='user' if i<len(blocks)-1 else 'developer',
        content=[dict(type='input_text',text=text)]) for i,text in enumerate(blocks)]
    assert ''.join(blocks)==render_input(public)
    return result
