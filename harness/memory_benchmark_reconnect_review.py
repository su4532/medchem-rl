"""Accept a narrow client reconnect notice only with a valid completed turn.

No authentication bypass, tool enablement, or new model sampling. Original
records and frozen source remain unchanged. Qwen remains cache-only.
"""
import argparse
import json
from pathlib import Path
import re

from benchmark import digest, save
import memory_benchmark as b
import memory_benchmark_notice_amendment as previous

PATTERN = re.compile(r'^Reconnecting\.\.\. [1-5]/5 \(unexpected status 403 Forbidden: Unknown error, url: wss://chatgpt\.com/backend-api/codex/responses, cf-ray: [0-9a-f]{16}-SEA\)$')
FALLBACK = re.compile(r'^Falling back from WebSockets to HTTPS transport\. unexpected status 403 Forbidden: Unknown error, url: wss://chatgpt\.com/backend-api/codex/responses, cf-ray: [0-9a-f]{16}-SEA$')
OPERATION = b.ROOT / 'operations/codex-reconnect-resume-2'


def is_notice(event):
    return ((event.get('type') == 'error' and PATTERN.fullmatch(event.get('message', '')))
            or (event.get('type') == 'item.completed' and event.get('item', {}).get('type') == 'error'
                and FALLBACK.fullmatch(event['item'].get('message', ''))))


def parse(events, returncode):
    filtered = [e for e in events if not is_notice(e)]
    return previous.parse_reviewed_events(filtered, returncode)


def install():
    previous.install()
    path = OPERATION / 'amendment.json'
    if not path.exists():
        return
    value = json.loads(path.read_text())
    assert value['code_sha256'] == digest(__file__)
    assert value['accepted_pattern'] == PATTERN.pattern
    assert value['accepted_fallback_pattern'] == FALLBACK.pattern
    old = json.loads((OPERATION/'previous-amendment.json').read_text())
    assert digest(OPERATION/'previous-review-code.py') == old['code_sha256']
    assert digest(OPERATION/'previous-amendment.json') == value['superseded_amendment_sha256']
    for entry in value['reviewed_records']:
        for name, sha in entry['source_hashes'].items():
            assert digest(b.ROOT / name) == sha
        assert digest(b.ROOT / entry['response_path']) == entry['response_sha256']
    b.codex.parse_completed_events = parse


def prepare():
    b.check(); previous.install()
    reviewed = []
    for file in b.ROOT.glob('replicate-*/runs/*/*/step-*.attempt-*.events.jsonl'):
        events = [json.loads(line) for line in file.read_text().splitlines()]
        notices = [e.get('message') or e['item']['message'] for e in events if is_notice(e)]
        if not notices:
            continue
        stem = str(file).removesuffix('.events.jsonl')
        receipt_path = Path(stem + '.receipt.json')
        assert receipt_path.exists()
        receipt = json.loads(receipt_path.read_text())
        if receipt['returncode'] != 0:
            continue
        answer, usage = parse(events, receipt['returncode'])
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
            notices=notices, source_hashes={str(f.relative_to(b.ROOT)): digest(f) for f in sources}))
    assert reviewed
    save(OPERATION / 'amendment.json', dict(code_sha256=digest(__file__), accepted_pattern=PATTERN.pattern,
        accepted_fallback_pattern=FALLBACK.pattern, superseded_amendment_sha256=digest(OPERATION/'previous-amendment.json'),
        reviewed_records=reviewed, inference_calls=0, completed_answers_resampled=0,
        previous_amendment_sha256=digest(previous.OPERATION/'amendment.json'),
        original_code_and_input_pins_unchanged=True,
        scope='Ignore exact transient client reconnect notices only if the original parser accepts one successful, tool-free completed answer with usage.'))
    print(json.dumps(dict(recovered_completed_answers=len(reviewed), inference_calls=0)))


def run_codex_only():
    install()
    assert (OPERATION / 'amendment.json').exists()
    original = b.ext.episode_result
    def cached_qwen_or_codex(root, row, arm, model, effort):
        if model == b.ext.QWEN:
            path = root / 'runs' / arm / row['environment_id'] / 'evaluation.private.json'
            return json.loads(path.read_text()) if path.exists() else dict(status='paused', arm=arm, environment=row['environment_id'])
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
    prepare() if a.command == 'prepare' else run_codex_only()
