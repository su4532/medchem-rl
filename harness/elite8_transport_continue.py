"""Disjoint continuation with evidenced, response-free TLS retries.

Original requests, failed receipts, frozen code and completed decisions remain
in place. Only the evidence directory for an unobserved failed call changes.
"""
import argparse
import asyncio
import fcntl
import json
import os
from pathlib import Path
import time

from benchmark import digest, save
import elite8_run as base
import elite8_codex as transport
from elite8_usage_recovery import recover
from gap95_run import immutable


def response_free_tls_failure(directory):
    """Strict read-only proof; never authorizes retrying a captured generation."""
    directory = Path(directory)
    for name in ('response.json', 'upstream-response.sse', 'tool-requests.json'):
        assert not (directory / name).exists(), f'Captured response exists: {name}'
    errors = json.loads((directory / 'forwarding-errors.json').read_text())
    assert errors == [dict(type='SSLError', status=None)], errors
    records = [json.loads(line) for line in (directory / 'rollout.jsonl').read_text().splitlines()]
    assert not transport.sdk.generated_calls(directory / 'rollout.jsonl')
    assert not transport.sdk.generation_batches(directory / 'rollout.jsonl')
    assert not any(r['type'] == 'token_usage_record' for r in records)
    assert not any(r['type'] == 'response_item' and
                   (r['payload'].get('role') == 'assistant' or
                    r['payload'].get('type') in ('function_call', 'reasoning')) for r in records)
    thread = json.loads((directory / 'thread.json').read_text())
    turn = json.loads((directory / 'turn.json').read_text())
    assert digest(thread['rollout_path']) == digest(directory / 'rollout.jsonl')
    events = [json.loads(line) for line in (directory / 'events.jsonl').read_text().splitlines()]
    completed = [e['params'] for e in events if e['method'] == 'turn/completed']
    failures = [e['params']['error'] for e in events if e['method'] == 'error']
    assert len(completed) == len(failures) == 1
    assert completed[0]['threadId'] == thread['thread_id'] == turn['thread_id']
    assert completed[0]['turn']['id'] == turn['turn_id']
    assert completed[0]['turn']['status'] == 'failed'
    assert failures[0]['codexErrorInfo'] == {'httpConnectionFailed': {'httpStatusCode': 502}}
    request = json.loads((directory / 'request.json').read_text())
    wire = json.loads((directory / 'sdk-wire-request.json').read_text())
    forwarded = json.loads((directory / 'upstream-wire-request.json').read_text())
    assert forwarded == transport.transform(wire, request['input'], request['model'], request['effort'])
    receipt = json.loads((directory / 'forwarding-receipt.json').read_text())
    assert digest(directory / 'sdk-wire-request.json') == receipt['sdk_request_sha256']
    assert digest(directory / 'upstream-wire-request.json') == receipt['upstream_request_sha256']
    return {p.name: digest(p) for p in directory.iterdir() if p.is_file()}


class Adapter:
    def __init__(self, root):
        self.root = root

    def __getattr__(self, name):
        return getattr(transport, name)

    async def call(self, runtime, directory, public, model, *args, **kwargs):
        directory = Path(directory).resolve()
        routing = self.root / 'transport-retries' / directory.relative_to(self.root)
        mapping = routing / 'routing.json'
        target = directory
        if mapping.exists():
            route = json.loads(mapping.read_text())
            assert all(digest(directory / p) == h for p, h in route['failed_evidence'].items())
            target = Path(route['retry_directory'])
        elif (directory / 'started.json').exists() and not (directory / 'response.json').exists():
            if (directory / 'forwarding-errors.json').exists():
                evidence = response_free_tls_failure(directory)
                target = routing / 'retry-1'
                immutable(mapping, dict(original_directory=str(directory), retry_directory=str(target),
                    failed_evidence=evidence, retry_limit=1, source_sha256=digest(__file__),
                    reason='SSL failure with no captured upstream response, generated call, assistant output, or usage. Same decision input, model and effort; no assay charged.'))
            else:
                recover(directory)
        if target != directory:
            request = json.loads((directory / 'request.json').read_text())
            assert request['input'] == public and request['model'] == model
            assert request['effort'] == kwargs['effort']
        try:
            return await transport.call(runtime, target, public, model, *args, **kwargs)
        except RuntimeError as error:
            if str(error) == 'Incomplete or multiple SDK generations':
                recover(target)
                return await transport.call(runtime, target, public, model, *args, **kwargs)
            if target == directory and (directory / 'forwarding-errors.json').exists():
                response_free_tls_failure(directory)
                return await self.call(runtime, directory, public, model, *args, **kwargs)
            raise


async def run(root):
    base.freeze(root)
    lock = (root / 'transport-continuation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert 'CONTINUATION HOLD' in (root / 'continuation.log').read_text()
    plan_path = root / 'transport-continuation-plan.json'
    rows = json.loads((root / 'manifest.private.json').read_text())['environments']
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
    else:
        jobs, prior_active = [], []
        for rep in range(1, 9):
            for eid in rows:
                for arm in base.ARMS:
                    if arm[0] == 'qwen-native':
                        continue
                    folder = root / 'episodes' / arm[0] / f'repeat-{rep}' / eid
                    if (folder / 'evaluation.private.json').exists():
                        continue
                    if folder.exists() and not (folder / 'continuation-interruption.json').exists():
                        prior_active.append(str(folder))
                    else:
                        jobs.append(dict(arm=arm[0], eid=eid, rep=rep))
        plan = dict(jobs=jobs, prior_active=prior_active, maximum_combined_gpt_concurrency=12,
                    source_files={str(Path(__file__).resolve()): digest(__file__),
                                  str(Path(__file__).with_name('elite8_usage_recovery.py')):
                                  digest(Path(__file__).with_name('elite8_usage_recovery.py'))})
        immutable(plan_path, plan)
    assert all(digest(p) == h for p, h in plan['source_files'].items())
    base.codex = Adapter(root)
    queue, hold, active = asyncio.Queue(), asyncio.Event(), 0
    for job in plan['jobs']:
        queue.put_nowait(job)

    def prior_count():
        return sum(not (Path(p) / 'evaluation.private.json').exists() and
                   not (Path(p) / 'continuation-interruption.json').exists() for p in plan['prior_active'])

    async def worker():
        nonlocal active
        while not queue.empty() and not hold.is_set():
            while active + prior_count() >= 12 and not hold.is_set():
                await asyncio.sleep(1)
            if hold.is_set() or queue.empty():
                break
            job = queue.get_nowait()
            folder = root / 'episodes' / job['arm'] / f"repeat-{job['rep']}" / job['eid']
            if (folder / 'evaluation.private.json').exists():
                continue
            active += 1
            try:
                arm = next(a for a in base.ARMS if a[0] == job['arm'])
                result = await base.episode(root, rows[job['eid']], arm, job['rep'])
                print(json.dumps(dict(arm=arm[0], repeat=job['rep'], target=rows[job['eid']]['target'],
                                      passed=result['pass'], assays=result['metrics']['additional_assays'])), flush=True)
            except Exception as error:
                hold.set()
                save(folder / 'transport-continuation-interruption.json',
                     dict(type=type(error).__name__, message=str(error), time=time.time()))
                print('TRANSPORT CONTINUATION HOLD', type(error).__name__, str(error), flush=True)
            finally:
                active -= 1
    save(root / 'transport-continuation-controller.json', dict(pid=os.getpid(), started_at_unix=time.time()))
    await asyncio.gather(*(worker() for _ in range(12)))
    save(root / 'transport-continuation-finished.json',
         dict(held=hold.is_set(), remaining=queue.qsize(), finished_at_unix=time.time()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    asyncio.run(run(parser.parse_args().output.resolve()))
