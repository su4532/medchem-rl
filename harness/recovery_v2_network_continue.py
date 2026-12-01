"""Resume the twelve response-free network/routing interruptions, with evidence.

Frozen calls and scientific settings remain unchanged. Each audited stage gets
one new attempt; captured decisions are always replayed, never resampled.
"""
import argparse
import asyncio
import collections
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

from benchmark import digest, save
from gap95_run import immutable
import recovery_v2_tail as tail
import recovery_v2_continue as cont
import recovery_v2_pilot as pilot
import recovery_v2_protocol as protocol
import elite8_codex as transport

VERSION = 'recovery-v2-response-free-network-continuation-v1'
PREFIX = 'network-continuation'
load = tail.load


def prove_response_free(d):
    d = Path(d)
    for name in ('upstream-response.sse', 'response.json', 'tool-requests.json',
                 'decision.json', 'cache-validation.json', 'decision-recovery.json'):
        assert not (d / name).exists(), f'Captured output or decision: {name}'
    request = load(d / 'request.json')
    assert request['model'] in ('gpt-6-luna', 'gpt-6-astra')
    assert request['input_text'] == protocol.render_input(request['input'])
    thread, turn = load(d / 'thread.json'), load(d / 'turn.json')
    assert thread['thread_id'] == turn['thread_id']
    assert digest(thread['rollout_path']) == digest(d / 'rollout.jsonl')
    records = [json.loads(line) for line in (d / 'rollout.jsonl').read_text().splitlines()]
    assert not transport.sdk.generated_calls(d / 'rollout.jsonl')
    assert not transport.sdk.generation_batches(d / 'rollout.jsonl')
    assert not any(r['type'] == 'token_usage_record' or (r['type'] == 'response_item' and
                   (r['payload'].get('role') == 'assistant' or
                    r['payload'].get('type') in ('function_call', 'reasoning'))) for r in records)
    contexts = [r['payload'] for r in records if r['type'] == 'turn_context']
    assert len(contexts) == 1
    assert contexts[0]['turn_id'] == turn['turn_id']
    assert contexts[0]['model'] == request['model'] and contexts[0]['effort'] == request['effort']
    events = [json.loads(line) for line in (d / 'events.jsonl').read_text().splitlines()]
    assert not any(e['method'] == 'thread/tokenUsage/updated' for e in events)
    assert not any(e['params'].get('item', {}).get('type') in
                   ('dynamicToolCall', 'agentMessage', 'reasoning') for e in events)
    ends = [e['params'] for e in events if e['method'] == 'turn/completed']
    errors = [e['params'] for e in events if e['method'] == 'error']
    assert len(ends) == len(errors) == 1
    assert ends[0]['threadId'] == errors[0]['threadId'] == thread['thread_id']
    assert ends[0]['turn']['id'] == errors[0]['turnId'] == turn['turn_id']
    assert ends[0]['turn']['status'] == 'failed' and errors[0]['willRetry'] is False
    if (d / 'forwarding-errors.json').exists():
        assert load(d / 'forwarding-errors.json') == [dict(type='URLError', status=None)]
        assert errors[0]['error']['codexErrorInfo'] == {'httpConnectionFailed': {'httpStatusCode': 502}}
        tail.wire_proof(d)
        kind = 'url_error_before_response'
    else:
        assert errors[0]['error']['message'] == 'workspace routing discovery failed'
        assert all(not (d / name).exists() for name in
                   ('sdk-wire-request.json', 'upstream-wire-request.json', 'forwarding-receipt.json'))
        kind = 'workspace_routing_failed_before_request'
    return dict(kind=kind, files=tail.proof_files(d), usage_unknown=True,
                captured_output=False, committed_assay=False)


def audit(root):
    cont.bind(); pilot.freeze(root)
    prior = load(root / 'tail-finished.json')
    stages = []
    for folder in map(Path, prior['unresolved']):
        assert not (folder / 'evaluation.private.json').exists()
        unfinished = [d for d in folder.glob('cycle-*/*/attempt-*')
                      if (d / 'started.json').exists() and not (d / 'decision.json').exists()]
        assert len(unfinished) == 1
        d = unfinished[0]
        stages.append(dict(directory=str(d), evidence=prove_response_free(d)))
    assert len(stages) == 12
    assert collections.Counter(s['evidence']['kind'] for s in stages) == {
        'url_error_before_response': 10, 'workspace_routing_failed_before_request': 2}
    # Completed decisions and the earlier partially captured output cannot retry.
    negatives = [p.parent for p in list((root / 'episodes').glob('*/*/*/cycle-*/*/attempt-*/response.json'))[:2]]
    negatives += [p.parent for p in (root / 'episodes').glob('*/*/*/cycle-*/*/attempt-*/decision-recovery.json')]
    assert len(negatives) >= 3
    for d in negatives:
        try: prove_response_free(d)
        except AssertionError: pass
        else: raise AssertionError('Captured decision permitted to retry')
    value = dict(status='PASS', version=VERSION, source_sha256=digest(__file__),
                 dependencies={str(Path(m.__file__).resolve()): digest(m.__file__) for m in (tail, cont)},
                 inference_calls=0, retry_limit_per_stage=1, stages=stages,
                 negative_output_checks=len(negatives), prompt_and_scoring_unchanged=True)
    immutable(root / f'{PREFIX}-audit.json', value)
    return dict(status='PASS', stages=len(stages), kinds=dict(collections.Counter(
        s['evidence']['kind'] for s in stages)), inference_calls=0)


class Adapter:
    def __init__(self, root, audit):
        self.root = root
        self.stages = {s['directory']: s['evidence'] for s in audit['stages']}
        self.normal = tail.Adapter(root)

    async def call(self, runtime, directory, public, model, *args, **kwargs):
        d = Path(directory).resolve()
        if str(d) not in self.stages:
            return await self.normal.call(runtime, d, public, model, *args, **kwargs)
        proof = self.stages[str(d)]
        assert all(digest(d / name) == sha for name, sha in proof['files'].items())
        request = load(d / 'request.json')
        assert request['input'] == public and request['model'] == model and request['effort'] == kwargs['effort']
        routing = self.root / 'network-retries' / d.relative_to(self.root)
        target = routing / 'retry-1'
        immutable(routing / 'routing.json', dict(original_directory=str(d), retry_directory=str(target),
                  failed_evidence=proof, retry_limit=1, source_sha256=digest(__file__)))
        # Frozen transport has no automatic retry of this new attempt.
        response = await transport.call(runtime, target, public, model, *args, **kwargs)
        immutable(routing / 'resolution.json', dict(status='decision_captured',
                  response_sha256=digest(target / 'response.json'), thread_id=response['thread_id'],
                  prior_decision_resampled=False, assay_charged_by_retry=False))
        return response


def report(root, final=False):
    result = pilot.report(root, final=final)
    unknown = sum(bool(u.get('usageUnavailable')) for p in (root / 'episodes').glob('*/*/*/evaluation.private.json')
                  for u in load(p)['usages'])
    if unknown:
        result['usage_accounting'] = dict(unknown_stage_receipts=unknown,
            note='Token totals and cache fractions cover known receipts only; missing usage is not imputed.')
        save(root / 'summary.json', result)
        with (root / 'REPORT.txt').open('a') as f:
            f.write(f'\nUsage limitation: {unknown} finalized tool decision(s) lack complete usage receipts. Token/cache statistics cover known receipts only.\n')
    return result


async def run(root):
    cont.bind(); pilot.freeze(root)
    audit = load(root / f'{PREFIX}-audit.json')
    assert audit['source_sha256'] == digest(__file__)
    assert all(digest(p) == sha for p, sha in audit['dependencies'].items())
    locks = []
    for name in ('network-continuation.lock', 'tail.lock', 'continuation.lock', 'controller.lock'):
        handle = (root / name).open('a'); fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB); locks.append(handle)
    rows = load(root / 'manifest.private.json')['environments']; jobs = []
    for s in audit['stages']:
        folder = Path(s['directory']).parents[2]
        arm, repeat, eid = folder.relative_to(root / 'episodes').parts
        if not (folder / 'evaluation.private.json').exists():
            jobs.append((folder, rows[eid], next(a for a in pilot.ARMS if a[0] == arm), int(repeat.split('-')[1])))
    immutable(root / f'{PREFIX}-plan.json', dict(jobs=[str(j[0]) for j in jobs], concurrency=12,
              source_sha256=digest(__file__), audit_sha256=digest(root / f'{PREFIX}-audit.json')))
    shutil.copy2(__file__, root / f'{PREFIX}-source.py')
    save(root / f'{PREFIX}-controller.json', dict(pid=os.getpid(), started_at_unix=time.time(), queued=len(jobs)))
    pilot.base.codex = Adapter(root, audit); failed = []
    async def worker(job):
        folder, row, arm, rep = job
        try:
            result = await pilot.base.episode(root, row, arm, rep)
            immutable(folder / f'{PREFIX}-resolution.json', dict(status='completed',
                      evaluation_sha256=digest(folder / 'evaluation.private.json'), source_sha256=digest(__file__)))
            print(json.dumps(dict(arm=arm[0], target=row['target'], repeat=rep, passed=result['pass'])), flush=True)
        except Exception as error:
            failed.append(str(folder))
            save(folder / f'{PREFIX}-interruption.json', dict(type=type(error).__name__, message=str(error), time=time.time()))
            print('UNRESOLVED', str(folder), type(error).__name__, str(error), flush=True)
        report(root)
    await asyncio.gather(*(worker(job) for job in jobs))
    pilot.base.verify(root); result = report(root, final=True)
    save(root / f'{PREFIX}-finished.json', dict(unresolved=failed, completed=result['completed'], expected=320, finished_at_unix=time.time()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['audit', 'run'])
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args(); root = args.output.resolve()
    if args.action == 'audit': print(json.dumps(audit(root)))
    else: asyncio.run(run(root))
