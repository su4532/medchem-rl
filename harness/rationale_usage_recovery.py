"""Recover missing usage notifications from complete persisted SDK evidence.

Versioned runner amendment: the frozen inference transport is unchanged. Only
the exact missing-usage-notification case is admitted after independent checks.
Raw evidence is never edited, and a captured decision is never queried again.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil

from benchmark import digest, save
from compact_tool_benchmark import check, immutable
from compact_tool_launch import launch
from compact_tool_verify import verify
from frontier100_rationale_run import report
import state_tool_codex as codex
from state_tool_protocol import canonical, strict_json

VERSION = 'persisted-usage-recovery-v1'
ORIGINAL_CALL = codex.call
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
            and contexts[0]['model'] == request['model'] and contexts[0]['effort'] == request['effort'] == 'high',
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
    require(user_text == canonical(request['input']), 'Persisted input differs from the request')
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
    result = receipt_from_evidence(directory)
    evidence = {p.name: digest(p) for p in directory.iterdir() if p.is_file()}
    immutable(directory / 'usage-recovery.json', dict(version=VERSION, inference_calls=0,
        reason='Only the SDK token-usage notification was absent; original persisted receipt and native handoff agree.',
        source=str(Path(__file__).resolve()), source_sha256=digest(__file__), evidence=evidence))
    immutable(directory / 'response.json', result)
    return result


async def recovered_call(runtime, directory, public, model, overrides=None, timeout=900):
    try:
        return await ORIGINAL_CALL(runtime, directory, public, model, overrides, timeout)
    except RuntimeError as error:
        if str(error) != 'Incomplete SDK generation evidence':
            raise
        result = recover(directory)
        print(json.dumps(dict(event='persisted_usage_recovered', decision=str(directory), inference_retries=0)), flush=True)
        return result


def repair_existing(root):
    """Preserve the original hold/interruption records, then unblock proven cases."""
    with (root / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failures = sorted(root.glob('episodes/*/repeat-*/*/*/infrastructure-interruption.json'))
        prepared = []
        for failure in failures:
            value = json.loads(failure.read_text())
            require(value['message'] == 'Incomplete SDK generation evidence', 'Unknown interruption; inspection required')
            unfinished = [p for p in failure.parent.glob('decision-*')
                          if (p / 'started.json').exists() and not (p / 'response.json').exists()]
            require(len(unfinished) == 1, 'Expected exactly one interrupted decision')
            receipt_from_evidence(unfinished[0])
            prepared.append((failure, unfinished[0]))
        hold = root / 'controller-hold.json'
        if hold.exists():
            require(bool(prepared), 'Hold has no recoverable interrupted decision')
            held = json.loads(hold.read_text())
            require(any(json.loads(p.read_text()) == held for p, _ in prepared), 'Hold is not the reviewed interruption')
        archive = root / 'recovery' / VERSION
        archive.mkdir(parents=True, exist_ok=True)
        for failure, directory in prepared:
            recover(directory)
            target = archive / failure.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            require(not target.exists(), 'Previous recovery archive already exists')
            failure.rename(target)
        if hold.exists():
            hold.rename(archive / hold.name)
        for name in ['progress.json', 'process.json', 'summary.json', 'SUMMARY.txt']:
            source = root / name
            if source.exists() and not (archive / name).exists():
                shutil.copy2(source, archive / name)
        return len(prepared)


async def run(root):
    config = check(root)
    home = codex.require_isolation()
    prior = json.loads((root / 'launch.json').read_text())
    require(str(home) == prior['codex_home'], 'Recovery must use the original private state')
    amendment = root / 'recovery' / VERSION
    amendment.mkdir(parents=True, exist_ok=True)
    immutable(amendment / 'amendment.json', dict(version=VERSION, source_sha256=digest(__file__),
        configuration_sha256=digest(root / 'configuration.json'), codex_home=str(home),
        change='Admit missing usage notifications only when original persisted usage, complete generation, model, input, turn completion and native invocation independently agree.',
        unchanged='Frozen inference transport, model/effort, prompts, actions, scoring, history, original raw evidence, SDK and binary.',
        original_protocol_failures='Retained without retry or replacement.'))
    if not (amendment / Path(__file__).name).exists():
        shutil.copy2(__file__, amendment / Path(__file__).name)
    repaired = repair_existing(root)
    print(json.dumps(dict(event='recovery_review_complete', recovered_decisions=repaired, new_model_calls=0)), flush=True)
    codex.call = recovered_call
    try:
        await launch(root, prior['concurrency'])
        verification = verify(root)
        print(json.dumps({k:v for k,v in verification.items() if k != 'episodes'}), flush=True)
    finally:
        print(json.dumps(report(root)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.output.resolve()))
