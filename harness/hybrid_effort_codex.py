"""Official AsyncCodex native tools: continuous and rationale-only history."""
from __future__ import annotations

import asyncio
from importlib.metadata import version
import json
import os
from pathlib import Path
import queue
import shutil
import time
import tomllib

from benchmark import digest, save
import memory_history_sdk as sdk
from hybrid_effort_protocol import InvalidToolCall, POLICY_INSTRUCTIONS, canonical, render_input, strict_json, tools
from openai_codex.client import CodexClient
from openai_codex.api import AsyncThread
from openai_codex.generated.v2_all import ThreadStartResponse

HERE = Path(__file__).resolve().parent


class _DeferredReply(dict):
    pass


class ToolCodexClient(CodexClient):
    """Small pinned-SDK bridge for asynchronous dynamic-tool server requests.

    SDK 0.168.0's default reader handles server requests synchronously. Defer only
    item/tool/call replies so its reader can still receive turn interruption and
    usage events. The official SDK owns transport, routing and authentication.
    The offline wire audit is the compatibility test for these two hooks.
    """
    def __init__(self, config):
        super().__init__(config)
        self.tool_requests = queue.Queue()

    def _handle_server_request(self, message):
        if message.get('method') == 'item/tool/call':
            self.tool_requests.put(message)
            return _DeferredReply()
        # Tools other than the supplied environment tools are disabled.
        return {'decision': 'decline'}

    def _write_message(self, payload):
        if isinstance(payload.get('result'), _DeferredReply):
            return
        super()._write_message(payload)

    def reply(self, request, output):
        self._write_message(dict(id=request['id'], result=dict(success=True,
            contentItems=[dict(type='inputText', text=canonical(output))])))


def tool_client(config):
    if version('openai-codex') != '0.168.0':
        raise RuntimeError('Dynamic-tool SDK bridge needs re-auditing after SDK version changes')
    client = sdk.AsyncCodex(config)
    client._client._sync = ToolCodexClient(config)
    return client


async def start_thread(client, model, runtime):
    # dynamicTools is documented by app-server but not yet exposed by the SDK's
    # high-level thread_start signature. Use its typed request escape hatch.
    started = await client._client.request('thread/start', dict(model=model,
        approvalPolicy='never', sandbox='read-only', cwd=str(runtime / 'empty'),
        ephemeral=False, baseInstructions=POLICY_INSTRUCTIONS, developerInstructions='',
        serviceTier='priority', dynamicTools=[dict(type='namespace', name='medchem',
            description='Measured medicinal chemistry environment.',
            tools=[dict(type='function', **t) for t in tools()])]), response_model=ThreadStartResponse)
    return AsyncThread(client, started.thread.id)


def require_isolation():
    home = Path(os.environ.get('CODEX_HOME', '')).resolve()
    marker = home / 'benchmark-state.json'
    if not marker.is_file() or json.loads(marker.read_text()).get('inherit_instructions') is not False:
        raise RuntimeError('Launch through isolated_codex.py --exclude-instructions')
    if home == (Path.home() / '.codex').resolve():
        raise RuntimeError('Interactive Codex home is not a benchmark state directory')
    if any((home / name).exists() for name in ('AGENTS.md', 'AGENTS.override.md')):
        raise RuntimeError('Unexpected inherited instructions')
    return home


def prepare_runtime(directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'empty').mkdir(exist_ok=True)
    source = HERE / 'clean-frontier-20261113/runtime'
    shutil.copy2(source / 'model-catalog.json', directory / 'model-catalog.json')
    settings = json.loads((source / 'settings.json').read_text())
    settings['model_catalog_json'] = str(directory / 'model-catalog.json')
    settings['model_instructions_file'] = str(directory / 'instructions.txt')
    (directory / 'instructions.txt').write_text(POLICY_INSTRUCTIONS + '\n')
    save(directory / 'settings.json', settings)


def configuration(runtime, directory, overrides=None, *, effort='high'):
    home = require_isolation()
    settings = {}
    # Disable every inherited MCP server by name without displaying config values.
    for path in [home / 'config.toml', *home.glob('*.config.toml')]:
        if path.is_file():
            for name in tomllib.loads(path.read_text()).get('mcp_servers', {}):
                settings[f'mcp_servers.{name}.enabled'] = False
    if effort not in ('low', 'medium', 'high'):
        raise ValueError('Unsupported benchmark reasoning effort')
    settings.update(overrides or {})
    settings['model_reasoning_effort'] = effort
    return sdk.configuration(runtime, settings)


def cached_result(directory):
    result = json.loads((directory / 'response.json').read_text())
    for name in ('rollout', 'events'):
        if digest(directory / (name + '.jsonl')) != result[name + '_sha256']:
            raise RuntimeError('Saved SDK evidence changed: ' + name)
    return result


def guard_event(record):
    if record['method'] in ('model/rerouted', 'thread/compacted'):
        raise RuntimeError('Model rerouting or compaction changes the experiment contract')
    item = record['params'].get('item', {})
    if record['method'] == 'item/started' and item.get('type') not in (
            'userMessage', 'agentMessage', 'reasoning', 'dynamicToolCall'):
        raise RuntimeError('Unexpected SDK tool or context compaction: ' + str(item.get('type')))


def generation_batches(rollout):
    """Complete generations, bounded by runtime response-usage receipts.

    Unlike tokenUsage notifications, these records are flushed before the native
    tool result is supplied. Validate the whole batch before committing an assay.
    This is another pinned-runtime contract covered by the offline wire audit.
    """
    batches, calls = [], []
    for line in rollout.read_text().splitlines(keepends=True):
        if not line.endswith('\n'):
            continue  # The SDK may still be writing the final record.
        record = json.loads(line)
        item = record.get('payload', {})
        if record['type'] == 'response_item' and item.get('type') == 'function_call':
            name = item['name']
            if item.get('namespace') not in (None, 'medchem'):
                name = item['namespace'] + '.' + name
            calls.append(dict(name=name, arguments=item['arguments'], call_id=item['call_id']))
        elif record['type'] == 'token_usage_record':
            batches.append(calls)
            calls = []
    return batches


def generated_calls(rollout):
    """Read original function-call items, not repaired or reserialized answers."""
    calls = []
    for line in rollout.read_text().splitlines():
        record = json.loads(line)
        item = record.get('payload', {})
        if record.get('type') == 'response_item' and item.get('type') == 'function_call':
            name = item['name']
            prefix = 'mcp__medchem__'
            namespace = item.get('namespace')
            if namespace and namespace not in ('medchem', 'mcp__medchem'):
                name = namespace + '.' + name
            calls.append(dict(name=name[len(prefix):] if name.startswith(prefix) else name,
                              arguments=item['arguments'], call_id=item['call_id']))
    return calls


async def call(runtime, directory, public, model, overrides=None, timeout=900, *, effort='high'):
    """Capture a complete native call, prevent continuation, retain raw evidence.

    A deliberate SDK interruption is a successful decision handoff only when the
    original call and matching native invocation are both recorded. It is
    never treated as an assay STOP. An unfinished attempt is not auto-retried.
    """
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    request = dict(model=model, effort=effort, input=public, input_text=render_input(public), tools=tools())
    request_path, result_path = directory / 'request.json', directory / 'response.json'
    if request_path.exists() and json.loads(request_path.read_text()) != request:
        raise RuntimeError('Saved request differs from current decision')
    if result_path.exists():
        return cached_result(directory)
    if (directory / 'started.json').exists():
        raise RuntimeError('Unfinished SDK attempt requires evidence review; no automatic resubmission')
    save(request_path, request)
    save(directory / 'tools.json', tools())
    save(directory / 'started.json', dict(started_at_unix=time.time()))
    events = []
    began = time.monotonic()
    home = require_isolation()
    async with tool_client(configuration(runtime, directory, overrides, effort=effort)) as client:
        thread = await start_thread(client, model, runtime)
        metadata = (await thread.read(include_turns=False)).thread
        rollout = Path(metadata.path).resolve()
        if not rollout.is_relative_to(home):
            raise RuntimeError('SDK thread escaped private state directory')
        save(directory / 'thread.json', dict(thread_id=thread.id, rollout_path=str(rollout)))
        handle = await thread.turn(render_input(public), effort=effort, summary='none')
        save(directory / 'turn.json', dict(thread_id=thread.id, turn_id=handle.id))

        async def consume():
            with (directory / 'events.jsonl').open('x') as stream:
                async for event in handle.stream():
                    record = dict(method=event.method, params=event.payload.model_dump(mode='json', by_alias=True))
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                    stream.flush()
                    events.append(record)
                    guard_event(record)

        consumer = asyncio.create_task(consume())
        handoff = False
        try:
            async with asyncio.timeout(timeout):
                while not consumer.done():
                    # The native invocation contains a complete function call. The
                    # deferred reply prevents an automatic history-bearing
                    # continuation while the controller ends this decision.
                    if not client._client._sync.tool_requests.empty():
                        await thread.read(include_turns=False)
                        if not generation_batches(rollout):
                            await asyncio.sleep(.02)
                            continue
                        invocations = []
                        while not client._client._sync.tool_requests.empty():
                            invocations.append(client._client._sync.tool_requests.get_nowait())
                        save(directory / 'tool-requests.json', invocations)
                        handoff = True
                        await handle.interrupt()
                        break
                    await asyncio.sleep(.02)
                await consumer
        except BaseException:
            await handle.interrupt()
            consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)
            raise
        # read() flushes the persisted thread before evidence is copied.
        await thread.read(include_turns=True)
        shutil.copy2(rollout, directory / 'rollout.jsonl')
        provider_errors = [e['params']['error'] for e in events if e['method'] == 'error']
        if provider_errors:
            raise RuntimeError('SDK provider error: ' + json.dumps(provider_errors))
        calls = generated_calls(directory / 'rollout.jsonl')
        batches = generation_batches(directory / 'rollout.jsonl')
        if len(batches) != 1:
            raise RuntimeError('Unexpected SDK continuation within a rationale-only decision')
        completions = [e['params']['turn'] for e in events if e['method'] == 'turn/completed']
        usages = [e['params']['tokenUsage'] for e in events if e['method'] == 'thread/tokenUsage/updated']
        invocations = json.loads((directory / 'tool-requests.json').read_text()) if handoff else []
        if not usages and len(completions) == 1:
            # The original generation can outlive a dropped usage notification.
            # This validator requires the original persisted usage receipt,
            # matching input/model/turn, and one complete native handoff.
            from hybrid_effort_usage_recovery import receipt_from_evidence
            recovered = receipt_from_evidence(directory)
            recovered['elapsed_seconds'] = time.monotonic() - began
            save(result_path, recovered)
            return recovered
        if not usages or len(completions) != 1:
            raise RuntimeError('Incomplete SDK generation evidence')
        status = completions[0]['status']
        if handoff:
            if status != 'interrupted' or not calls or not invocations:
                raise RuntimeError('Invalid SDK decision handoff')
            # Multiple calls are retained for the protocol validator to reject.
            for invocation in invocations:
                params = invocation['params']
                if not any(c['name'] == params['tool'] and
                           json.loads(c['arguments']) == params['arguments'] for c in calls):
                    raise RuntimeError('Tool invocation differs from original generation')
        elif status != 'completed':
            raise RuntimeError('SDK failed before a decision was captured')
        result = dict(status='decision_captured' if handoff else 'no_tool_call',
            calls=calls, thread_id=thread.id, turn_id=handle.id,
            sdk_turn_status=status, intentional_decision_boundary=handoff,
            token_usage=usages[-1], elapsed_seconds=time.monotonic() - began,
            application_retries=0, rollout_sha256=digest(directory / 'rollout.jsonl'),
            events_sha256=digest(directory / 'events.jsonl'))
        save(result_path, result)
        return result


async def continuous(runtime, directory, initial, model, on_call, overrides=None, timeout=900, *, effort='high'):
    """A true native agent loop in one persistent thread, retaining reasoning.

    on_call synchronously validates, journals and executes one action, returning
    (public_tool_result, terminal). The callback owns environment state. A terminal
    action is recorded before interrupting; it never requests another model turn.
    Unfinished sessions require explicit evidence review, not blind resubmission.
    """
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / 'response.json'
    request = dict(model=model, effort=effort, input=initial, input_text=render_input(initial), tools=tools())
    request_path = directory / 'request.json'
    if request_path.exists() and json.loads(request_path.read_text()) != request:
        raise RuntimeError('Saved continuous request differs')
    if result_path.exists():
        return cached_result(directory)
    if (directory / 'started.json').exists():
        raise RuntimeError('Unfinished continuous session requires evidence review')
    save(request_path, request)
    save(directory / 'started.json', dict(started_at_unix=time.time()))
    events, requests = [], []
    home = require_isolation()
    failure = None
    async with tool_client(configuration(runtime, directory, overrides, effort=effort)) as client:
        thread = await start_thread(client, model, runtime)
        metadata = (await thread.read(include_turns=False)).thread
        rollout = Path(metadata.path).resolve()
        if not rollout.is_relative_to(home):
            raise RuntimeError('SDK thread escaped private state directory')
        save(directory / 'thread.json', dict(thread_id=thread.id, rollout_path=str(rollout)))
        handle = await thread.turn(render_input(initial), effort=effort, summary='none')
        save(directory / 'turn.json', dict(thread_id=thread.id, turn_id=handle.id))

        async def consume():
            with (directory / 'events.jsonl').open('x') as stream:
                async for event in handle.stream():
                    record = dict(method=event.method, params=event.payload.model_dump(mode='json', by_alias=True))
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                    stream.flush()
                    events.append(record)
                    guard_event(record)

        consumer = asyncio.create_task(consume())
        terminal = False
        accepted_calls = []
        try:
            # This is a per-decision timeout, not a 900-second limit on the episode.
            deadline = time.monotonic() + timeout
            while not consumer.done():
                if time.monotonic() > deadline:
                    raise TimeoutError('Continuous model decision timed out')
                request_queue = client._client._sync.tool_requests
                if request_queue.empty():
                    await asyncio.sleep(.02)
                    continue
                await thread.read(include_turns=False)
                batches = generation_batches(rollout)
                if len(batches) == len(accepted_calls):
                    await asyncio.sleep(.02)
                    continue
                if len(batches) != len(accepted_calls) + 1 or len(batches[-1]) != 1:
                    failure = 'Expected exactly one native tool call per generation'
                    await handle.interrupt()
                    break
                invocation = request_queue.get_nowait()
                requests.append(invocation)
                save(directory / 'tool-requests.json', requests)
                params = invocation['params']
                call = batches[-1][0]
                try:
                    if (call['name'] != params['tool'] or call['call_id'] != params['callId']
                            or strict_json(call['arguments']) != params['arguments']):
                        raise InvalidToolCall('Native invocation differs from original call')
                    output, terminal = on_call(call)
                except InvalidToolCall as exc:
                    failure = str(exc)
                    await handle.interrupt()
                    break
                accepted_calls.append(call)
                save(directory / f'tool-result-{len(requests)-1:03d}.json', output)
                if terminal:
                    await handle.interrupt()
                    break
                client._client._sync.reply(invocation, output)
                deadline = time.monotonic() + timeout
            await consumer
        except BaseException:
            await handle.interrupt()
            consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)
            raise
        await thread.read(include_turns=True)
        shutil.copy2(rollout, directory / 'rollout.jsonl')
        usages = [e['params']['tokenUsage'] for e in events if e['method'] == 'thread/tokenUsage/updated']
        completed = [e['params']['turn'] for e in events if e['method'] == 'turn/completed']
        if len(completed) != 1 or (terminal and completed[0]['status'] != 'interrupted'):
            raise RuntimeError('Incomplete continuous-session evidence')
        if completed[0]['status'] == 'failed':
            raise RuntimeError('Continuous SDK transport failed')
        result = dict(status='complete' if terminal else 'protocol_failure', failure=failure or
            (None if terminal else 'Model ended without assay/stop'), thread_id=thread.id,
            turn_id=handle.id, sdk_turn_status=completed[0]['status'],
            intentional_terminal_boundary=terminal, token_usage=usages,
            calls=generated_calls(directory / 'rollout.jsonl'), accepted_calls=accepted_calls,
            application_retries=0,
            rollout_sha256=digest(directory / 'rollout.jsonl'), events_sha256=digest(directory / 'events.jsonl'))
        save(result_path, result)
        return result
