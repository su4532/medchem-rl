"""Qwen native tool streaming bridge for fresh elite-recovery SDK decisions."""
from __future__ import annotations

import copy
import json
import time
from urllib.request import Request, build_opener

from benchmark import save, digest
from pocket_qwen64_bridge import MODEL, ENDPOINT, MAX_TOKENS, TEMPERATURE, load_key, NoRedirect
from gap95_protocol import POLICY_INSTRUCTIONS

MAX_TOKENS = 131072


def payload(body):
    """Input has already passed gap95_cache.transform's exact wire contract."""
    assert body['model'] == MODEL and body['reasoning']['effort'] == 'high'
    assert not body.get('previous_response_id') and not body.get('tools')
    messages = []
    for item in body['input']:
        if item['type'] == 'message':
            messages.append(dict(role='system' if item['role'] == 'developer' else item['role'],
                                 content=''.join(p['text'] for p in item['content'])))
        elif item['type'] not in ('additional_tools', 'configuration_update'):
            raise ValueError('Unexpected input item')
    assert messages[0] == dict(role='system', content=POLICY_INSTRUCTIONS)
    # Qwen requires the sole system message first. Preserve every subsequent
    # task/history/state byte in one user message; late systems can be dropped.
    messages = [messages[0], dict(role='user', content=''.join(m['content'] for m in messages[1:]))]
    namespace = next(x for x in body['input'] if x['type'] == 'additional_tools')
    offered = []
    for tool in namespace['tools'][0]['tools']:
        function = copy.deepcopy(tool)
        function.pop('type')
        offered.append(dict(type='function', function=function))
    return dict(model=MODEL, messages=messages, tools=offered, tool_choice='auto',
                parallel_tool_calls=False, max_tokens=MAX_TOKENS, temperature=TEMPERATURE,
                stream=True, stream_options=dict(include_usage=True))


def assemble(text):
    calls = {}; content = []; reasoning = []; usage = None; finish = None; done = False; identity = None
    for line in text.splitlines():
        if not line.startswith('data:'): continue
        if done: raise ValueError('Data after DONE')
        value = line[5:].strip()
        if value == '[DONE]': done = True; continue
        chunk = json.loads(value)
        if chunk.get('error'): raise ValueError('Upstream stream error')
        if chunk.get('model'):
            if chunk['model'] != MODEL: raise ValueError('Model rerouted')
            identity = chunk['model']
        if chunk.get('usage'): usage = chunk['usage']
        choices = chunk.get('choices') or []
        if len(choices) > 1: raise ValueError('Multiple choices')
        for choice in choices:
            if choice.get('index', 0) != 0: raise ValueError('Unexpected choice')
            delta = choice.get('delta') or {}
            if delta.get('role') not in (None, 'assistant'): raise ValueError('Unexpected role')
            for part in delta.get('tool_calls') or []:
                index = part['index']
                call = calls.setdefault(index, dict(id=None, name='', arguments=''))
                if part.get('id'):
                    if call['id'] not in (None, part['id']): raise ValueError('Tool ID changed')
                    call['id'] = part['id']
                function = part.get('function') or {}
                call['name'] += function.get('name') or ''
                call['arguments'] += function.get('arguments') or ''
            if delta.get('content'): content.append(delta['content'])
            if delta.get('reasoning_content') or delta.get('reasoning'):
                reasoning.append(delta.get('reasoning_content') or delta['reasoning'])
            if choice.get('finish_reason'):
                if finish: raise ValueError('Repeated finish')
                finish = choice['finish_reason']
    if not done or identity != MODEL or not usage or finish not in ('stop', 'tool_calls'):
        raise ValueError('Incomplete/truncated Qwen generation; inspect preserved stream')
    return dict(model=MODEL, calls=[calls[i] for i in sorted(calls)], content=''.join(content),
                reasoning_content=''.join(reasoning), usage=usage, finish_reason=finish)


def responses_sse(raw):
    output = []
    for i, call in enumerate(raw['calls']):
        output.append(dict(type='function_call', id=f'fc_qwen_{i}', call_id=call['id'] or f'call_qwen_{i}',
                           namespace='medchem', name=call['name'], arguments=call['arguments'], status='completed'))
    if raw['content']:
        output.append(dict(type='message', id='msg_qwen', role='assistant', status='completed',
                           content=[dict(type='output_text', text=raw['content'], annotations=[])]))
    u = raw['usage']
    usage = dict(input_tokens=u['prompt_tokens'], output_tokens=u['completion_tokens'],
                 total_tokens=u.get('total_tokens', u['prompt_tokens'] + u['completion_tokens']),
                 input_tokens_details=dict(cached_tokens=(u.get('prompt_tokens_details') or {}).get('cached_tokens', 0)))
    if 'reasoning_tokens' in (u.get('completion_tokens_details') or {}):
        usage['output_tokens_details'] = dict(reasoning_tokens=u['completion_tokens_details']['reasoning_tokens'])
    response = dict(id='resp_qwen', object='response', status='completed', model=MODEL, output=output, usage=usage)
    events = [dict(type='response.created', response=dict(response, status='in_progress', output=[]))]
    for i, item in enumerate(output):
        events += [dict(type='response.output_item.added', output_index=i, item=item),
                   dict(type='response.output_item.done', output_index=i, item=item)]
    events.append(dict(type='response.completed', response=response))
    return ''.join('data: ' + json.dumps(e) + '\n\n' for e in events).encode()


def request(body, directory, mock=None, heartbeat=lambda: None):
    wire = payload(body)
    save(directory / 'qwen-wire-request.json', wire)
    start = time.monotonic()
    if mock:
        text = mock(wire)
        (directory / 'qwen-upstream.sse').write_text(text)
    else:
        key = load_key()
        req = Request(ENDPOINT, data=json.dumps(wire).encode(), headers={
            'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json', 'Accept': 'text/event-stream'})
        with build_opener(NoRedirect()).open(req, timeout=180) as response:
            with (directory / 'qwen-upstream.sse').open('x') as stream:
                for line in response:
                    stream.write(line.decode().replace(key, '[redacted]')); stream.flush(); heartbeat()
                    if time.monotonic() - start > 7200: raise TimeoutError('Qwen wall limit')
        text = (directory / 'qwen-upstream.sse').read_text()
    raw = assemble(text)
    save(directory / 'qwen-response.json', raw)
    save(directory / 'qwen-receipt.json', dict(model=MODEL, effort='native thinking',
         reasoning_effort_sent=False, max_tokens=MAX_TOKENS, temperature=TEMPERATURE,
         reasoning_characters=len(raw['reasoning_content']), elapsed_seconds=time.monotonic() - start,
         hashes={name: digest(directory / name) for name in
                 ('qwen-wire-request.json', 'qwen-upstream.sse', 'qwen-response.json')}))
    return responses_sse(raw)
