"""Fresh official-SDK calls through the existing Qwen streaming bridge."""
import asyncio
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path[:0] = [str(PROJECT/'harness'), str(PROJECT/'gepa_strategy_20261127/source')]
from common import SYSTEM, SHAPED_INSTRUCTIONS, canonical, save
from budget import task_rules
from hybrid_effort_codex import configuration, require_isolation
from memory_history_sdk import normalize_events
from openai_codex import AsyncCodex, ApprovalMode, Sandbox
import pocket_qwen64_bridge as bridge_library

MODEL = bridge_library.MODEL
MAX_TOKENS = 8192
TEMPLATE_ROOT = PROJECT/'harness/elite8-qwen-corrected-20261126'


def verify_template(wire, usage=None):
    from elite8_template_check import render
    from tokenizers import Tokenizer
    rendered=render((TEMPLATE_ROOT/'official-chat-template.jinja').read_text(),wire)
    assert all(m['content'] in rendered for m in wire['messages'])
    tokenizer=Tokenizer.from_file(str(TEMPLATE_ROOT/'official-tokenizer.json'))
    expected=len(tokenizer.encode(rendered,add_special_tokens=False).ids)
    assert expected+MAX_TOKENS<=65536
    if usage is not None:
        assert abs(usage['prompt_tokens']-expected)<=max(32,.01*expected), (usage['prompt_tokens'],expected)
    return dict(full_public_content_preserved=True,estimated_prompt_tokens=expected,
        reported_prompt_tokens=usage['prompt_tokens'] if usage else None,
        template_sha256=hashlib.sha256((TEMPLATE_ROOT/'official-chat-template.jinja').read_bytes()).hexdigest())


def payload(body):
    if body.get('model') != MODEL or body.get('tools') or body.get('previous_response_id'):
        raise ValueError('Unexpected model, tools, or inherited response')
    systems, users = [], []
    if body.get('instructions'):
        systems.append(body['instructions'])
    for item in body.get('input', []):
        if item.get('type', 'message') != 'message':
            raise ValueError('Only fresh text messages are allowed')
        parts = item['content']
        if any(p.get('type') not in ('input_text', 'output_text') for p in parts):
            raise ValueError('Non-text input')
        text = '\n'.join(p['text'] for p in parts)
        if item['role'] in ('system', 'developer'):
            systems.append(text)
        elif item['role'] == 'user':
            users.append(text)
        else:
            raise ValueError('Previous assistant output must not be replayed')
    systems = list(dict.fromkeys(systems))
    if len(systems) != 1 or len(users) != 1:
        raise ValueError('Expected exactly one policy and one current observation')
    envelope = json.loads(users[0])
    if set(envelope) != {'observation', 'sampling_seed'}:
        raise ValueError('Unexpected public envelope')
    obs = envelope['observation']
    valid_rules=[task_rules(p) for p in (5,10)]
    if obs['task'] not in valid_rules or obs['response_token_limit'] != MAX_TOKENS:
        raise ValueError('Observation contract mismatch')
    percent=(5,10)[valid_rules.index(obs['task'])]
    if not systems[0].startswith(SYSTEM) or not systems[0].endswith(obs['task']):
        raise ValueError('System and observation budget contracts differ')
    assert obs['total_measurements_allowed']==obs['environment_compounds']*percent//100
    wire=dict(model=MODEL, messages=[dict(role='system', content=systems[0]),
        dict(role='user', content=canonical(obs))], max_tokens=MAX_TOKENS,
        temperature=.6, seed=envelope['sampling_seed'], stream=True,
        stream_options=dict(include_usage=True), tools=[], tool_choice='none')
    verify_template(wire)
    return wire


# Reuse its credential loader, authenticated loopback server, streaming parser,
# durable receipts, no-retry guard and Responses encoder. Only payload mapping
# differs from Pocket Explorer; the imported source is never edited.
bridge_library.chat_payload = payload

# The previous run lost connections before receiving HTTP headers at 90 seconds.
# Increase only the connection/read timeout; preserve zero automatic retries and
# the existing 1800-second generation limit and all original streaming evidence.
_build_opener=bridge_library.build_opener
class PatientOpener:
    def __init__(self,*handlers):self.inner=_build_opener(*handlers)
    def open(self,request,timeout=90):return self.inner.open(request,timeout=300)
bridge_library.build_opener=PatientOpener


def prepare_runtime():
    runtime = ROOT/'qwen-runtime'
    (runtime/'empty').mkdir(parents=True, exist_ok=True)
    source = PROJECT/'harness/clean-frontier-20261113/runtime'
    row = copy.deepcopy(next(m for m in json.loads((source/'model-catalog.json').read_text())['models']
                             if m['slug'] == 'gpt-6-astra'))
    row.update(slug=MODEL, display_name='Qwen GEPA endpoint', description='Fixed endpoint inference',
        model_messages=None, base_instructions=SYSTEM, context_window=65536, max_context_window=65536,
        input_modalities=['text'], use_responses_lite=False, supports_experimental_context=False,
        supports_image_detail_original=False, node_repl_disabled=True, shell_type='disabled',
        apply_patch_tool_type=None, experimental_supported_tools=[], supports_search_tool=False,
        tool_mode='direct', multi_agent_version='disabled')
    save(runtime/'model-catalog.json', dict(models=[row]))
    settings = json.loads((source/'settings.json').read_text())
    settings.update(model_catalog_json=str(runtime/'model-catalog.json'),
                    model_instructions_file=str(runtime/'instructions.txt'))
    save(runtime/'settings.json', settings)
    (runtime/'instructions.txt').write_text(SYSTEM+'\n')
    return runtime


async def call(directory, obs, strategy, sampling_seed, *, mock_endpoint=None):
    require_isolation()
    deadline_path=ROOT/'started.json'
    allowance=min(1850,json.loads(deadline_path.read_text())['deadline']-time.time()) if deadline_path.exists() else 1850
    if allowance<=0:raise TimeoutError('Endpoint experiment reached its fixed wall deadline')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    request = dict(model=MODEL, observation=obs, strategy=strategy, sampling_seed=sampling_seed,
                   max_tokens=MAX_TOKENS, temperature=.6, mock=mock_endpoint is not None)
    request_path = directory/'request.json'
    if request_path.exists() and json.loads(request_path.read_text()) != request:
        raise RuntimeError('Saved request changed')
    if (directory/'response.json').exists():
        result = json.loads((directory/'response.json').read_text())
        for name, sha in result['evidence_hashes'].items():
            if hashlib.sha256((directory/name).read_bytes()).hexdigest() != sha:
                raise RuntimeError('Saved model evidence changed')
        return result
    if (directory/'started.json').exists():
        raise RuntimeError('Unresolved SDK call; no automatic resubmission')
    save(request_path, request)
    save(directory/'started.json', dict(unix=time.time()))
    runtime = ROOT/'qwen-runtime'
    key = 'offline-test-credential' if mock_endpoint else bridge_library.load_key()
    bridge = bridge_library.Bridge(directory/'bridge', key,
        endpoint=mock_endpoint or bridge_library.ENDPOINT)
    started = time.monotonic()
    with bridge:
        prefix = 'model_providers.gepa_qwen.'
        overrides = {'model_provider':'gepa_qwen', 'forced_login_method':'chatgpt',
            prefix+'name':'GEPA Qwen bridge', prefix+'wire_api':'responses',
            prefix+'base_url':f'http://127.0.0.1:{bridge.server.server_port}/v1',
            prefix+'http_headers.X-Pocket-Bridge-Token':bridge.token,
            prefix+'requires_openai_auth':False, prefix+'supports_websockets':False,
            prefix+'request_max_retries':0, prefix+'stream_max_retries':0,
            prefix+'stream_idle_timeout_ms':1850000}
        events=[]
        async with AsyncCodex(configuration(runtime, directory, overrides, effort='high')) as client:
            thread = await client.thread_start(model=MODEL, approval_mode=ApprovalMode.deny_all,
                sandbox=Sandbox.read_only, cwd=str(runtime/'empty'), ephemeral=False,
                base_instructions=strategy, developer_instructions='', service_tier='priority')
            save(directory/'thread.json', dict(thread_id=thread.id))
            turn = await thread.turn(canonical(dict(observation=obs,sampling_seed=sampling_seed)),
                                     effort='high', summary='none')
            save(directory/'turn.json', dict(thread_id=thread.id,turn_id=turn.id))
            async with asyncio.timeout(allowance):
                with (directory/'events.jsonl').open('x') as f:
                    async for event in turn.stream():
                        record=dict(method=event.method, params=event.payload.model_dump(mode='json',by_alias=True))
                        f.write(json.dumps(record)+'\n');f.flush();events.append(record)
                        if event.method in ('model/rerouted','thread/compacted'):
                            raise RuntimeError('Model routing or context changed')
        normalize_events(events)
    folders=list((directory/'bridge').glob('request-*'))
    assert len(folders)==1
    raw=json.loads((folders[0]/'upstream-response.json').read_text())
    wire=json.loads((folders[0]/'upstream-wire.json').read_text())
    assert wire['messages']==[dict(role='system',content=strategy),dict(role='user',content=canonical(obs))]
    assert wire['seed']==sampling_seed and raw['finish_reason']=='stop'
    save(directory/'template-audit.json',verify_template(wire,None if mock_endpoint else raw['usage']))
    names=['request.json','events.jsonl','bridge/request-0000/upstream-wire.json',
           'bridge/request-0000/upstream.sse','bridge/request-0000/upstream-response.json',
           'bridge/request-0000/receipt.json']
    result=dict(text=raw['content'], reasoning=raw['reasoning_content'], usage=raw['usage'],
        elapsed_seconds=time.monotonic()-started,
        provider_seconds=json.loads((folders[0]/'receipt.json').read_text())['elapsed_seconds'],
        evidence_hashes={n:hashlib.sha256((directory/n).read_bytes()).hexdigest() for n in names})
    save(directory/'response.json',result)
    return result
