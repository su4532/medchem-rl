"""Reviewed client-notice parser amendment; original inference inputs stay frozen.

Only two exact WebSocket fallback notifications are ignored. The original
parser still requires one completed answer, usage, a successful exit and no
model tool events. Qwen remains cache-only while its key is blocked.
"""
import argparse
import json
from pathlib import Path

from benchmark import digest, save
import memory_benchmark as b

NOTICES = {
    'Falling back from WebSockets to HTTPS transport. stream disconnected before completion: Network is unreachable (os error 51)',
    'Falling back from WebSockets to HTTPS transport. stream disconnected before completion: idle timeout waiting for websocket',
}
BASE_PARSER = b.codex.parse_completed_events
OPERATION = b.ROOT / 'operations/codex-notice-resume-1'


def parse_reviewed_events(events, returncode):
    filtered = [e for e in events if not (e.get('type') == 'item.completed'
        and e.get('item', {}).get('type') == 'error' and e['item'].get('message') in NOTICES)]
    return BASE_PARSER(filtered, returncode)


def install():
    path = OPERATION / 'amendment.json'
    if not path.exists():
        return
    amendment = json.loads(path.read_text())
    assert amendment['code_sha256'] == digest(__file__)
    assert amendment['exact_client_notices'] == sorted(NOTICES)
    for entry in amendment['reviewed_records']:
        for file, sha in entry['source_hashes'].items():
            assert digest(b.ROOT / file) == sha
        assert digest(b.ROOT / entry['response_path']) == entry['response_sha256']
    b.codex.parse_completed_events = parse_reviewed_events


def prepare():
    b.check()
    reviewed = []
    for file in b.ROOT.glob('replicate-*/runs/*/*/step-*.attempt-*.events.jsonl'):
        events = [json.loads(s) for s in file.read_text().splitlines()]
        found = [e['item']['message'] for e in events if e.get('type') == 'item.completed'
                 and e.get('item', {}).get('type') == 'error' and e['item'].get('message') in NOTICES]
        if not found:
            continue
        stem = str(file).removesuffix('.events.jsonl')
        receipt_path = Path(stem + '.receipt.json')
        assert receipt_path.exists(), 'Wait for the active call to finish'
        receipt = json.loads(receipt_path.read_text())
        if receipt['returncode'] != 0:
            # Failed attempts remain untouched; only completed answers can be
            # recovered by this parser amendment.
            continue
        answer, usage = parse_reviewed_events(events, receipt['returncode'])
        assert receipt['returncode'] == 0
        prefix = Path(stem.split('.attempt-')[0])
        request_path = Path(str(prefix) + '.request.json')
        request = json.loads(request_path.read_text())
        assert request['model'] in ['gpt-6-astra', 'gpt-6-luna']
        assert request['tools'] == [] and request['tool_choice'] == 'none'
        command_path = Path(stem + '.command.json')
        args = json.loads(command_path.read_text())
        schema = args[args.index('--output-schema') + 1]
        runtime = b.ROOT / file.relative_to(b.ROOT).parts[0] / 'runtime'
        assert args == b.codex.command(runtime, schema, request['model'], request['reasoning']['effort'])
        rec = dict(response=dict(status='completed', model=None, usage=usage,
            output=[dict(type='message', role='assistant', content=[dict(type='output_text', text=answer)])]),
            transport=dict(route='codex_cli_chatgpt_sign_in', requested_model=request['model'],
                requested_effort=request['reasoning']['effort'], returned_model=None, tool_events=0,
                elapsed_seconds=receipt['elapsed_seconds'], attempt=receipt['attempt'],
                reconnect_notifications=sum(e.get('type') == 'error' and bool(b.codex.RECONNECT.fullmatch(e.get('message', ''))) for e in events),
                thread_id=next(e['thread_id'] for e in events if e['type'] == 'thread.started')))
        response_path = Path(str(prefix) + '.response.json')
        if response_path.exists():
            assert json.loads(response_path.read_text()) == rec
        else:
            save(response_path, rec)
        sources = [file, receipt_path, request_path, command_path, Path(stem + '.stderr.txt')]
        reviewed.append(dict(response_path=str(response_path.relative_to(b.ROOT)), response_sha256=digest(response_path),
            notices=found, source_hashes={str(f.relative_to(b.ROOT)): digest(f) for f in sources}))
    assert reviewed
    value = dict(code_sha256=digest(__file__), exact_client_notices=sorted(NOTICES),
                 reviewed_records=reviewed, inference_calls=0, completed_answers_resampled=0,
                 original_code_and_input_pins_unchanged=True,
                 scope='Client transport notices only; completed answers, usage, requests and scoring are unchanged.')
    save(OPERATION / 'amendment.json', value)
    print(json.dumps(dict(recovered_completed_answers=len(reviewed), inference_calls=0)))


def run_codex_only():
    install()
    assert (OPERATION / 'amendment.json').exists()
    original = b.ext.episode_result
    def cached_qwen_or_codex(root, row, arm, model, effort):
        if model == b.ext.QWEN:
            path = root / 'runs' / arm / row['environment_id'] / 'evaluation.private.json'
            if path.exists():
                return json.loads(path.read_text())
            return dict(status='paused', arm=arm, environment=row['environment_id'])
        return original(root, row, arm, model, effort)
    b.ext.episode_result = cached_qwen_or_codex
    try:
        b.run(codex_workers=24, qwen_workers=1)
    finally:
        b.ext.episode_result = original


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['prepare', 'run-codex-only'])
    a = p.parse_args()
    if a.command == 'prepare':
        prepare()
    else:
        run_codex_only()
