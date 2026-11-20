"""Offline SDK wire audit, and a bounded six-call live cache probe."""
import argparse
import ast
import asyncio
import copy
import json
from pathlib import Path

from benchmark import digest, save
import cache_layout_codex as codex
from cache_layout import VERSION, cache_key, content_blocks, transform
from luna_retry_protocol import render_input

HERE = Path(__file__).resolve().parent


def mock_response(body):
    call = dict(type='function_call', id='fc_mock', call_id='call_mock',
                name='stop', namespace='medchem', arguments='{"rationale":"Offline cache transport audit."}',
                status='completed')
    reason = dict(type='reasoning', id='rs_mock', summary=[], encrypted_content='OFFLINE_HIDDEN_MUST_NOT_REAPPEAR')
    response = dict(id='resp_mock', object='response', status='completed', model=body['model'],
                    output=[reason, call], usage=dict(input_tokens=2000, output_tokens=30, total_tokens=2030,
                        input_tokens_details=dict(cached_tokens=0), output_tokens_details=dict(reasoning_tokens=10)))
    events = [dict(type='response.created', response=dict(response, status='in_progress', output=[]))]
    for index, item in enumerate(response['output']):
        events.extend([dict(type='response.output_item.added', output_index=index, item=item),
                       dict(type='response.output_item.done', output_index=index, item=item)])
    events.append(dict(type='response.completed', response=response))
    return ''.join('data: ' + json.dumps(event) + '\n\n' for event in events).encode()


def states(start_decision=19):
    root = HERE / ('hybrid100-noref-triplicate-20261116/astra-high/episodes/rationale_only/'
                   'repeat-1/gpt-6-astra/bindingdb_patents_03e70763ad022d15__dd401e0a4371')
    return [json.loads((root / f'decision-{step:03d}/input.json').read_text()) for step in range(start_decision, start_decision + 3)]


def freeze_sources(output):
    pending, paths = [Path(__file__)], set()
    while pending:
        path = pending.pop().resolve()
        if path in paths:
            continue
        paths.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([x.name for x in node.names] if isinstance(node, ast.Import) else
                     [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in names:
                candidate = HERE / (name.split('.')[0] + '.py')
                if candidate.exists():
                    pending.append(candidate)
    paths.update((HERE.parent / 'pilot/medchem_env').glob('*.py'))
    hashes = {str(path): digest(path) for path in sorted(paths)}
    for path in paths:
        target = output / 'source' / path.relative_to(HERE.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    save(output / 'sources.json', hashes)
    return hashes


async def audit(output, live=False, start_decision=19, identical_control=False):
    output = output.resolve()
    if output.exists():
        raise RuntimeError('Use a new probe directory; never overwrite or blindly retry')
    output.mkdir(parents=True)
    source_hashes = freeze_sources(output)
    runtime = output / 'runtime'
    codex.prepare_runtime(runtime)
    conditions = [('gpt-6-astra', 'low'), ('gpt-6-luna', 'high')] if live else [
        ('gpt-6-astra', effort) for effort in ('low', 'medium', 'high')
    ] + [('gpt-6-luna', 'high')]
    publics = states(start_decision)
    if identical_control:
        publics = [publics[0], publics[0], publics[1]]
    reports = []
    for model, effort in conditions:
        thread_ids, keys = [], []
        for step, public in enumerate(publics):
            directory = output / f'{model}-{effort}-{step}'
            result = await codex.call(runtime, directory, public, model,
                                      timeout=300 if live else 45, effort=effort,
                                      _mock=None if live else mock_response)
            wire = json.loads((directory / 'upstream-wire-request.json').read_text())
            users = [x for x in wire['input'][2:] if x.get('type') == 'message']
            user = dict(content=[part for x in users for part in x['content']])
            assert ''.join(x['text'] for x in user['content']) == render_input(public)
            assert 'OFFLINE_HIDDEN_MUST_NOT_REAPPEAR' not in json.dumps(wire)
            assert not any('prompt_cache_breakpoint' in x for x in user['content'])
            assert len(user['content']) == len(public['assay_history']) + 2
            assert all(x['role'] == 'user' for x in users[:-1]) and users[-1]['role'] == 'developer'
            assert 'prompt_cache_options' not in wire
            original = json.loads((directory / 'sdk-wire-request.json').read_text())
            for item in original['input']:
                item.pop('id', None)
            comparable = copy.deepcopy(wire)
            comparable['prompt_cache_key'] = original['prompt_cache_key']
            position = next(i for i, x in enumerate(comparable['input']) if x.get('role') == 'user')
            comparable['input'][position:position+len(users)] = [original['input'][position]]
            assert comparable == original
            if step and publics[step - 1] != public:
                previous = content_blocks(publics[step - 1])
                previous_prefix = ''.join(x['text'] for x in previous[:-1])
                current = content_blocks(public)
                current_prefix = ''.join(x['text'] for x in current[:-2])
                assert previous_prefix == current_prefix
            thread_ids.append(result['thread_id'])
            keys.append(wire['prompt_cache_key'])
            assert result['intentional_decision_boundary']
            replay = await codex.call(runtime, directory, public, model, effort=effort,
                                     _mock=None if live else mock_response)
            assert replay == result
            reports.append(dict(model=model, effort=effort, step=step,
                                usage=result['token_usage']['last'], thread_id=result['thread_id'], cache_key=keys[-1]))
            save(output / 'progress.json', reports)
            print(json.dumps(reports[-1]), flush=True)
        assert len(set(thread_ids)) == 3 and len(set(keys)) == 1
    if not live:
        original = json.loads((output / 'gpt-6-astra-low-0/sdk-wire-request.json').read_text())
        for mutate in ('history', 'developer', 'model', 'continuation'):
            bad = copy.deepcopy(original)
            if mutate == 'history':
                bad['input'].append(dict(type='reasoning', encrypted_content='PRIVATE'))
            elif mutate == 'developer':
                bad['input'][1]['content'][0]['text'] += ' UNEXPECTED AGENTS INSTRUCTIONS'
            elif mutate == 'model':
                bad['model'] = 'wrong-model'
            else:
                bad['previous_response_id'] = 'previous_hidden_state'
            try:
                transform(bad, publics[0], 'gpt-6-astra', 'low')
            except ValueError:
                pass
            else:
                raise AssertionError(mutate)
        # Rejection feedback changes only the final state message. The same
        # current legal choices, history and cache scope are retained.
        correction = copy.deepcopy(publics[0])
        correction['correction_feedback'] = dict(attempt=2, rejected_attempts=[
            dict(error='Compound is not currently available', rejected_calls=[
                dict(name='assay', arguments='{"compound_id":-1,"rationale":"invalid"}')])])
        corrected = copy.deepcopy(original)
        next(x for x in corrected['input'] if x.get('role') == 'user')['content'][0]['text'] = render_input(correction)
        transformed = transform(corrected, correction, 'gpt-6-astra', 'low')
        stable = transform(original, publics[0], 'gpt-6-astra', 'low')
        assert transformed['input'][:-2] == stable['input'][:-2]
        assert cache_key(correction, 'gpt-6-astra', 'low') == cache_key(publics[0], 'gpt-6-astra', 'low')
    assert all(digest(path) == sha for path, sha in source_hashes.items())
    report = dict(passed=True, version=VERSION, live=live, calls=len(reports), reports=reports,
                  source_files=source_hashes,
                  sdk_executable_sha256=digest(codex.sdk.sdk.executable()),
                  prompt_text_unchanged=True, prior_hidden_reasoning=0, mode='cacheable_history_messages',
                  start_decision=start_decision,
                  identical_control=identical_control,
                  current_state_role='developer',
                  source_states='Archived states for a transport-only probe, not new scored episodes',
                  live_cache_hits_verified=live and all(
                      any(x['usage']['cachedInputTokens'] > 0 for x in reports if x['model'] == m and x['step'] > 0)
                      for m, _ in conditions))
    save(output / 'audit.json', report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('reports', 'source_files')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--start-decision', type=int, default=19)
    parser.add_argument('--identical-control', action='store_true')
    args = parser.parse_args()
    asyncio.run(audit(args.output, args.live, args.start_decision, args.identical_control))
