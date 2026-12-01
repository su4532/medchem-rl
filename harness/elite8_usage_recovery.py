"""Read-only usage recovery for exact hybrid effort v7 request evidence."""
import json
from benchmark import digest
import gap95_sdk as codex
from gap95_protocol import render_input
from exact_jump_protocol import strict_json

VERSION = 'elite8-persisted-usage-recovery-v1'
FIELDS = {
    'input_tokens': 'inputTokens', 'cached_input_tokens': 'cachedInputTokens',
    'cache_write_input_tokens': 'cacheWriteInputTokens', 'output_tokens': 'outputTokens',
    'reasoning_output_tokens': 'reasoningOutputTokens', 'total_tokens': 'totalTokens',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_lines(path):
    text = path.read_text()
    require(text.endswith('\n'), 'Incomplete final evidence record')
    return [json.loads(line) for line in text.splitlines()]


def receipt_from_evidence(directory, *, require_missing_usage=True):
    """No writes, SDK requests, model calls, or state transitions."""
    request = json.loads((directory / 'request.json').read_text())
    thread = json.loads((directory / 'thread.json').read_text())
    turn = json.loads((directory / 'turn.json').read_text())
    events = load_lines(directory / 'events.jsonl')
    records = load_lines(directory / 'rollout.jsonl')
    tid, turnid = thread['thread_id'], turn['turn_id']
    require(turn['thread_id'] == tid, 'Thread identity differs')
    require(digest(thread['rollout_path']) == digest(directory / 'rollout.jsonl'),
            'Private SDK rollout differs from archived evidence')
    for event in events:
        codex.guard_event(event)
    notified = [e['params']['tokenUsage'] for e in events if e['method'] == 'thread/tokenUsage/updated']
    require(not notified or not require_missing_usage, 'Usage notification is already present')
    completed = [e['params'] for e in events if e['method'] == 'turn/completed']
    require(len(completed) == 1, 'Expected one completion notification')
    completion = completed[0]
    require(completion['threadId'] == tid and completion['turn']['id'] == turnid,
            'Completion belongs to a different turn')
    require(completion['turn']['status'] == 'interrupted' and completion['turn'].get('error') is None,
            'Turn did not reach an intentional interrupted boundary')
    contexts = [r['payload'] for r in records if r['type'] == 'turn_context']
    require(len(contexts) == 1 and contexts[0]['turn_id'] == turnid
            and contexts[0]['model'] == request['model'] and contexts[0]['effort'] == request['effort'] and request['effort'] in ('low', 'medium', 'high'),
            'Model, effort, or turn context differs')
    started = [r['payload'] for r in records if r['type'] == 'event_msg'
               and r['payload'].get('type') == 'task_started']
    aborted = [r['payload'] for r in records if r['type'] == 'event_msg'
               and r['payload'].get('type') == 'turn_aborted']
    require(len(started) == len(aborted) == 1 and started[0]['turn_id'] == aborted[0]['turn_id'] == turnid
            and aborted[0]['reason'] == 'interrupted', 'Persisted turn boundary is incomplete')
    users = [r['payload'] for r in records if r['type'] == 'response_item'
             and r['payload'].get('type') == 'message' and r['payload'].get('role') == 'user']
    require(bool(users), 'No persisted user input')
    user_text = ''.join(part.get('text', '') for part in users[0]['content'])
    require(user_text == request['input_text'] == render_input(request['input']), 'Persisted input differs from the request')
    calls = codex.generated_calls(directory / 'rollout.jsonl')
    batches = codex.generation_batches(directory / 'rollout.jsonl')
    require(len(batches) == 1 and len(calls) == len(batches[0]) == 1,
            'Expected exactly one generated native call and one complete generation')
    invocations = json.loads((directory / 'tool-requests.json').read_text())
    require(len(invocations) == 1, 'Expected exactly one native invocation')
    invocation = invocations[0]
    params = invocation['params']
    require(invocation['method'] == 'item/tool/call' and params['threadId'] == tid
            and params['turnId'] == turnid and params.get('namespace') == 'medchem',
            'Native invocation identity differs')
    call = calls[0]
    require(call['call_id'] == params['callId'] and call['name'] == params['tool']
            and strict_json(call['arguments']) == params['arguments'],
            'Generated call differs from native invocation')
    usage_records = [r['payload'] for r in records if r['type'] == 'token_usage_record']
    require(len(usage_records) == 1, 'Expected exactly one persisted usage receipt')
    usage = usage_records[0]
    require(usage['thread_id'] == tid and usage['turn_id'] == turnid and bool(usage['response_id']),
            'Usage receipt belongs to a different generation')
    require(usage['usage'] == usage['turn_token_usage'] == usage['thread_token_usage'],
            'Fresh-thread usage totals disagree')
    for key in FIELDS:
        require(type(usage['usage'].get(key)) is int and usage['usage'][key] >= 0,
                'Missing or invalid persisted usage count')
    require(usage['usage']['input_tokens'] + usage['usage']['output_tokens'] == usage['usage']['total_tokens'],
            'Persisted token totals disagree')
    values = {target: usage['usage'][source] for source, target in FIELDS.items()}
    token_usage = dict(last=values, total=dict(values), modelContextWindow=started[0]['model_context_window'])
    require(token_usage['modelContextWindow'] > 0, 'Missing persisted context window')
    if notified:
        require(notified[-1] == token_usage, 'Persisted usage differs from SDK notification')
    return dict(status='decision_captured', calls=calls, thread_id=tid, turn_id=turnid,
        sdk_turn_status='interrupted', intentional_decision_boundary=True, token_usage=token_usage,
        elapsed_seconds=None, application_retries=0,
        rollout_sha256=digest(directory / 'rollout.jsonl'), events_sha256=digest(directory / 'events.jsonl'),
        recovery=dict(version=VERSION, usage_source='Original persisted token_usage_record',
            context_window_source='Original task_started record', elapsed_seconds_note='Original monotonic elapsed time was not saved.'))


def recover(directory):
    from pathlib import Path
    from gap95_run import immutable
    import elite8_codex as transport
    directory = Path(directory)
    require(not (directory/'response.json').exists(), 'Response already normalized')
    result = receipt_from_evidence(directory)
    request = json.loads((directory/'request.json').read_text())
    original = json.loads((directory/'sdk-wire-request.json').read_text())
    forwarded = json.loads((directory/'upstream-wire-request.json').read_text())
    require(forwarded == transport.transform(original, request['input'], request['model'], request['effort']),
            'Wire transformation differs')
    receipt = json.loads((directory/'forwarding-receipt.json').read_text())
    for key, name in [('sdk_request_sha256','sdk-wire-request.json'),('upstream_request_sha256','upstream-wire-request.json')]:
        require(digest(directory/name)==receipt[key], 'Wire receipt mismatch')
    events = [json.loads(line[5:]) for line in (directory/'upstream-response.sse').read_text().splitlines()
              if line.startswith('data:') and '[DONE]' not in line]
    completed = [e['response'] for e in events if e.get('type')=='response.completed']
    require(len(completed)==1 and completed[0]['status']=='completed' and completed[0]['model']==request['model'],
            'Incomplete or rerouted upstream response')
    raw = completed[0]; u = raw['usage']; saved = result['token_usage']['last']
    require(u['input_tokens']==saved['inputTokens'] and u['output_tokens']==saved['outputTokens'] and
            u['total_tokens']==saved['totalTokens'] and u['input_tokens_details']['cached_tokens']==saved['cachedInputTokens'] and
            u['output_tokens_details']['reasoning_tokens']==saved['reasoningOutputTokens'], 'Upstream usage disagreement')
    raw_calls = [x for x in raw['output'] if x['type']=='function_call']
    require(len(raw_calls)==1 and raw_calls[0]['call_id']==result['calls'][0]['call_id'] and
            raw_calls[0]['arguments']==result['calls'][0]['arguments'], 'Raw native tool call differs')
    evidence = {p.name:digest(p) for p in directory.iterdir() if p.is_file()}
    immutable(directory/'usage-recovery.json',dict(version=VERSION,inference_calls=0,
        source_sha256=digest(__file__),evidence=evidence,
        reason='Completed raw upstream generation, original persisted usage, and native invocation agree; SDK usage notification absent.'))
    immutable(directory/'cache-validation.json',dict(version=transport.VERSION,requests=1,
        upstream_response_sha256=digest(directory/'upstream-response.sse'),prior_hidden_reasoning=0,
        text_unchanged=True,current_state_role='developer',recovered_usage_notification=True))
    immutable(directory/'response.json',result)
    return result

