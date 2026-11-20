"""Independent Luna recall using the frozen Astra panel and official Codex SDK."""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jsonschema
import memory_history_sdk as sdk

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'luna-target-recall-20261113'
PARENT = HERE / 'patent-target-probes-20261112'
MODEL = 'gpt-6-luna'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def state_dir():
    state = Path(os.environ['CODEX_HOME']).resolve()
    assert state != (Path.home() / '.codex').resolve()
    marker = json.loads((state / 'benchmark-state.json').read_text())
    assert marker.get('inherit_instructions') is False
    assert Path(os.environ['CODEX_SQLITE_HOME']).resolve() == state / 'sqlite'
    assert (state / 'auth.json').is_symlink()
    assert not any((state / n).exists() for n in ['AGENTS.md', 'AGENTS.override.md'])
    return state


def request(tid):
    public = json.loads((ROOT / 'recall/public' / f'{tid}.json').read_text())
    # Reproduce the historical CLI's user message exactly, including its wrapper.
    inp = [{'role': 'user', 'content': json.dumps(public['input'], ensure_ascii=False)}]
    return dict(model=MODEL, effort='high', schema=public['schema'],
                prompt=public['instructions'] + '\n\nPublic episode context:\n' + json.dumps(inp, ensure_ascii=False))


def prepare():
    state = state_dir()
    ROOT.mkdir(exist_ok=False)
    recall = ROOT / 'recall'
    shutil.copytree(PARENT / 'recall/public', recall / 'public')
    shutil.copy2(PARENT / 'audit.json', ROOT / 'audit.json')
    runtime = ROOT / 'runtime'
    (runtime / 'empty').mkdir(parents=True)
    template = HERE / 'clean-frontier-20261113/runtime'
    shutil.copy2(template / 'model-catalog.json', runtime / 'model-catalog.json')
    shutil.copy2(PARENT / 'recall/runtime/instructions.txt', runtime / 'instructions.txt')
    settings = json.loads((template / 'settings.json').read_text())
    settings.update(model_catalog_json=str(runtime / 'model-catalog.json'),
                    model_instructions_file=str(runtime / 'instructions.txt'),
                    project_doc_max_bytes=0, user_instructions='', developer_instructions='')
    save(runtime / 'settings.json', settings)
    parent = json.loads((PARENT / 'recall/run.json').read_text())
    pins = {str(p): sha(p) for p in (recall / 'public').glob('*.json')}
    pins.update({str(p): sha(p) for p in runtime.glob('*') if p.is_file()})
    pins[str(ROOT / 'audit.json')] = sha(ROOT / 'audit.json')
    code = [Path(__file__).resolve(), Path(sdk.__file__).resolve(), HERE / 'benchmark.py', HERE / 'isolated_codex.py']
    for p in code:
        dest = ROOT / 'source' / p.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(p, dest)
        pins[str(p)] = sha(p)
    cfg = dict(protocol='luna-target-recall-sdk-isolated-v1', model=MODEL, effort='high',
        parent=str(PARENT), parent_run_sha256=sha(PARENT / 'recall/run.json'),
        targets=72, planned_calls=216, jobs=parent['jobs'], state_directory=str(state),
        executable=sdk.executable(), executable_sha256=sha(sdk.executable()),
        sdk_version=importlib.metadata.version('openai-codex'), pins=pins,
        prompt_match='Exact historical scientific user prompt, target inputs, response schema and shuffled job order.',
        historical_limitations=['Historical Astra used CLI ephemeral sessions and inherited AGENTS instructions; new Luna uses SDK persistent independent threads and excludes inherited instructions.',
          'Runtime version, account and model backend equivalence across run dates is not established.',
          'Elicited recall is not total model knowledge or proof of training-set memorization.'],
        verification='Same frozen target mapping and <=100 nM source-evidence rules; identity and assay caches are copied, never provided to inference.',
        retries='No automatic application-level resampling. Interrupted calls stop new dispatch pending evidence review.')
    save(recall / 'run.json', cfg)
    (ROOT / 'PROTOCOL.txt').write_text(
        'LUNA TARGET RECALL — 72 TARGET/SPECIES GROUPS, THREE FRESH CALLS EACH\n'
        'Requested gpt-6-luna/high, existing ChatGPT sign-in, no API-key fallback.\n'
        'Exact historical Astra scientific prompts and schema; zero tools and no cross-call answers.\n'
        'Official Python SDK, private persistent state, no global/project AGENTS instructions.\n'
        'Historical comparison is descriptive: Astra used CLI plus inherited instructions.\n'
        'Raw answers are immutable; no automatic retry of completed or interrupted answers.\n'
        'Verify names separately from exact stereochemical structures. External structures never count as recall.\n'
        'Use the historical identity/assay filter, retaining unsupported answers as unresolved.\n')
    print(json.dumps(dict(status='prepared', targets=72, planned_calls=216)))


def check():
    cfg = json.loads((ROOT / 'recall/run.json').read_text())
    assert str(state_dir()) == cfg['state_directory']
    for path, digest in cfg['pins'].items():
        assert sha(path) == digest, 'Changed frozen input/code: ' + path
    assert sha(sdk.executable()) == cfg['executable_sha256']
    assert importlib.metadata.version('openai-codex') == cfg['sdk_version']
    return cfg


async def start(client):
    return await sdk.start_thread(client, MODEL, ROOT / 'runtime', '')


async def audit():
    cfg = check()
    out = ROOT / 'preflight'
    out.mkdir(exist_ok=False)
    bodies = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            bodies.append(body)
            i = len(bodies)
            answer = dict(target_id=f'T{i:03}', compounds=[], coverage_note='Offline mock.', output_limited=False)
            item = dict(type='message', id=f'msg_{i}', role='assistant', status='completed',
                content=[dict(type='output_text', text=json.dumps(answer), annotations=[])])
            response = dict(id=f'resp_{i}', object='response', status='completed', model=body['model'],
                output=[item], usage=dict(input_tokens=100, output_tokens=10, total_tokens=110,
                input_tokens_details=dict(cached_tokens=0), output_tokens_details=dict(reasoning_tokens=0)))
            events = [dict(type='response.created', response=dict(response, status='in_progress', output=[])),
                dict(type='response.output_item.added', output_index=0, item=item),
                dict(type='response.output_item.done', output_index=0, item=item),
                dict(type='response.completed', response=response)]
            self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.end_headers()
            for event in events: self.wfile.write(('data: ' + json.dumps(event) + '\n\n').encode())
            self.wfile.flush()
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    overrides = {'model_provider': 'local_probe', 'model_providers.local_probe.name': 'Offline Luna recall audit',
        'model_providers.local_probe.base_url': f'http://127.0.0.1:{server.server_port}/v1',
        'model_providers.local_probe.wire_api': 'responses', 'model_providers.local_probe.requires_openai_auth': False,
        'model_providers.local_probe.supports_websockets': False,
        'model_providers.local_probe.request_max_retries': 0, 'model_providers.local_probe.stream_max_retries': 0}
    tids = []
    try:
        for tid in ['T001', 'T002']:
            async with sdk.AsyncCodex(sdk.configuration(ROOT / 'runtime', overrides)) as client:
                thread = await start(client)
                tids.append(thread.id)
                await sdk.call(thread, request(tid), out / tid)
                meta = (await thread.read(include_turns=False)).thread
                assert Path(meta.path).resolve().is_relative_to(state_dir())
        assert len(bodies) == 2 and len(set(tids)) == 2
        base = (ROOT / 'runtime/instructions.txt').read_text().strip()
        for tid, body in zip(['T001', 'T002'], bodies):
            req = request(tid)
            assert body['model'] == MODEL and body['reasoning']['effort'] == 'high'
            assert not body.get('tools') and not body.get('previous_response_id')
            messages = body['input']
            assert all(m.get('role') == 'developer' for m in messages[:-1])
            assert 1 <= len(messages[:-1]) <= 2
            assert all(m['content'] == [{'type': 'input_text', 'text': base}] or
                       m['content'] == [{'type': 'input_text', 'text': base + '\n'}] for m in messages[:-1])
            assert messages[-1]['role'] == 'user'
            assert messages[-1]['content'] == [{'type': 'input_text', 'text': req['prompt']}]
            assert body['text']['format']['schema'] == req['schema']
            assert 'AGENTS.md' not in json.dumps(body)
        save(out / 'audit.json', dict(status='PASS', inference_calls=0, requests=2, model=MODEL,
            effort='high', tools=0, inherited_instructions=0, independent_threads=True,
            exact_historical_user_messages=True, all_input_messages_allowlisted=True,
            state_directory=str(state_dir()), desktop_history_shared=False,
            executable_sha256=cfg['executable_sha256']))
        print('Offline wire audit PASS; zero inference calls.')
    finally:
        save(out / 'request-bodies.json', bodies)
        server.shutdown(); server.server_close()


async def run(workers, limit):
    cfg = check()
    assert json.loads((ROOT / 'preflight/audit.json').read_text())['status'] == 'PASS'
    recall = ROOT / 'recall'
    lock = (recall / 'runner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (recall / 'STOP_REQUESTED').exists(): raise RuntimeError('Stopped run requires evidence review')
    jobs = cfg['jobs'][:limit] if limit else cfg['jobs']
    queue = asyncio.Queue()
    for job in jobs: queue.put_nowait(job)
    results = []
    stopped = asyncio.Event()
    started = time.time()
    async with sdk.AsyncCodex(sdk.configuration(ROOT / 'runtime')) as client:
        account = (await client.account()).account
        assert account is not None and account.type == 'chatgpt', 'Existing ChatGPT sign-in required'
        async def worker():
            while not queue.empty() and not stopped.is_set():
                tid, rep = queue.get_nowait()
                directory = recall / 'calls' / tid / f'rep-{rep}'
                directory.mkdir(parents=True, exist_ok=True)
                try:
                    result_file = directory / 'result.json'
                    answer_file = recall / 'responses' / tid / f'rep-{rep}.json'
                    req = request(tid)
                    reqfile = directory / 'request.json'
                    if reqfile.exists(): assert json.loads(reqfile.read_text()) == req
                    else: save(reqfile, req)
                    if result_file.exists():
                        result = json.loads(result_file.read_text())
                        assert result['response_sha256'] == sha(answer_file)
                    else:
                        prefix = directory / 'call'
                        response_file = Path(str(prefix) + '.response.json')
                        if response_file.exists(): record = json.loads(response_file.read_text())
                        else:
                            assert not (directory / 'thread.json').exists(), 'Interrupted call requires review'
                            assert not Path(str(prefix) + '.events.jsonl').exists(), 'Interrupted event stream'
                            thread = await start(client)
                            save(directory / 'thread.json', dict(thread_id=thread.id, target_id=tid, replicate=rep))
                            record = await asyncio.wait_for(sdk.call(thread, req, prefix), timeout=900)
                        texts = [c['text'] for m in record['response']['output'] for c in m['content'] if c['type'] == 'output_text']
                        assert len(texts) == 1
                        answer = json.loads(texts[0])
                        jsonschema.validate(answer, req['schema'])
                        assert answer['target_id'] == tid
                        save(answer_file, answer)
                        result = dict(target_id=tid, replicate=rep, status='completed',
                            compounds=len(answer['compounds']), structures=sum(bool(c['isomeric_smiles']) for c in answer['compounds']),
                            output_limited=answer['output_limited'], usage=record['response']['usage'],
                            transport=dict(route='official_codex_python_sdk', model=MODEL, effort='high',
                                tool_events=record['tool_events'], thread_id=record['thread_id'],
                                elapsed_seconds=record['elapsed_seconds']), response_sha256=sha(answer_file))
                        save(result_file, result)
                except Exception as exc:
                    stopped.set(); (recall / 'STOP_REQUESTED').touch()
                    result = dict(target_id=tid, replicate=rep, status='error', error=repr(exc))
                    save(directory / 'error.json', result)
                results.append(result)
                save(recall / 'progress.json', dict(finished=len(results), planned=len(jobs), results=results))
                print(json.dumps(dict(target_id=tid, replicate=rep, status=result['status'],
                    compounds=result.get('compounds'), finished=len(results), planned=len(jobs))), flush=True)
        await asyncio.gather(*(worker() for _ in range(workers)))
    complete = len(results) == len(jobs) and all(r['status'] == 'completed' for r in results)
    save(recall / ('pilot-completion.json' if limit else 'completion.json'), dict(
        status='completed' if complete else 'incomplete', elapsed_seconds=time.time()-started,
        planned=len(jobs), completed=sum(r['status']=='completed' for r in results), results=results))
    if not complete: raise RuntimeError('Run incomplete; inspect retained error/events before continuing')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['prepare', 'audit', 'run'])
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    if args.command == 'prepare': prepare()
    elif args.command == 'audit': asyncio.run(audit())
    else: asyncio.run(run(args.workers, args.limit))
