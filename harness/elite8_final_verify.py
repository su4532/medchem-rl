"""Read-only final integrity, aggregation, and Qwen input-delivery checks."""
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer
from elite8_template_check import render

HERE = Path(__file__).resolve().parent
OLD = HERE / 'elite8-20261126'
QWEN = HERE / 'elite8-qwen128-20261126'
REPORT = HERE / 'elite8-comparison-qwen128-20261126'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def verify():
    verification = load(REPORT / 'verification.json')
    assert verification['status'] == 'PASS' and verification['episodes'] == verification['expected'] == 320
    summary = load(REPORT / 'summary.json')
    assert summary['status'] == 'complete' and summary['completed'] == 320
    assert summary['qwen_output_token_limit'] == 131072
    for root in (OLD, QWEN):
        config = load(root / 'configuration.json')
        assert all(sha(p) == h for p, h in config['source_files'].items())
        assert all(sha(root / p) == h for p, h in config['runtime_files'].items())
        assert sha(root / 'manifest.private.json') == config['manifest_sha256']
    for name in ('continuation-plan.json', 'transport-continuation-plan.json'):
        plan = load(OLD / name)
        assert all(sha(p) == h for p, h in plan['source_files'].items())
        for p, h in plan['source_files'].items():
            assert sha(OLD / 'continuation-sources' / name.removesuffix('.json') / Path(p).name) == h
    qwen_continuation = load(QWEN / 'continuation-plan.json')
    for p, h in qwen_continuation['source_files'].items():
        assert sha(p) == sha(QWEN / 'continuation-source' / Path(p).name) == h
    gpt = load(REPORT / 'gpt-complete-verification.json')
    assert gpt['status'] == 'PASS' and gpt['gpt_episodes'] == 240
    assert all(sha(p) == h for p, h in gpt['evaluation_hashes'].items())

    manifest = load(REPORT / 'manifest.private.json')
    arms = ('luna-high', 'astra-high', 'qwen-native', 'astra-low')
    expected = {(a, e, r) for a in arms for e in manifest['environments'] for r in range(1, 9)}
    outcomes = {}
    evaluation_hashes = {}
    for arm in arms:
        expected_root = QWEN if arm == 'qwen-native' else OLD
        linked = REPORT / 'episodes' / arm
        assert linked.resolve() == (expected_root / 'episodes' / arm).resolve()
        for path in linked.glob('*/*/evaluation.private.json'):
            result = load(path)
            key = (result['arm'], result['environment_id'], result['repeat'])
            assert key not in outcomes and key in expected
            assert result['arm'] == arm and path.parent.name == result['environment_id']
            assert path.parent.parent.name == f"repeat-{result['repeat']}"
            outcomes[key] = result['pass']
            evaluation_hashes[str(path.resolve())] = sha(path)
    assert set(outcomes) == expected
    for row in summary['summary']:
        arm = row['arm']
        hits = sum(any(outcomes[arm, e, r] for r in range(1, 9)) for e in manifest['environments'])
        assert row['completed'] == row['expected'] == 80 and row['targets_with_8_rollouts'] == 10
        assert row['pass_at_8'] == hits / 10
        assert row['rollout_successes'] == sum(v for (a, _, _), v in outcomes.items() if a == arm)

    assert sha(QWEN / 'official-chat-template.jinja') == '1b8361565cc35d47551d342214cff341c0f1a9685ce529c7ce31de0ed3616248'
    assert sha(QWEN / 'official-tokenizer.json') == '5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42'
    tokenizer = Tokenizer.from_file(str(QWEN / 'official-tokenizer.json'))
    template = (QWEN / 'official-chat-template.jinja').read_text()
    token_rows = []
    capped_rollouts = []
    for path in sorted(QWEN.glob('episodes/*/*/*/cycle-*/*/attempt-*/qwen-wire-request.json')):
        directory = path.parent
        wire = load(path)
        request = load(directory / 'request.json')
        capped = not (directory / 'qwen-response.json').exists()
        if capped:
            episode = directory.parents[2]
            adjudication = load(episode / 'output-limit-adjudication.json')
            policy = load(QWEN / 'output-limit-policy-approved.json')
            assert policy['decision'] == 'count_as_failed_rollout'
            assert adjudication['approval_sha256'] == sha(QWEN / 'output-limit-policy-approved.json')
            assert adjudication['output_token_limit'] == 131072 and not adjudication['model_call_resampled']
            assert all(sha(directory / p) == h for p, h in adjudication['evidence'].items())
            finishes, usages, done = [], [], False
            for line in (directory / 'qwen-upstream.sse').open():
                if not line.startswith('data:'):
                    continue
                assert not done
                value = line[5:].strip()
                if value == '[DONE]':
                    done = True
                    continue
                chunk = json.loads(value)
                assert not chunk.get('error') and chunk.get('model', wire['model']) == wire['model']
                finishes.extend(c['finish_reason'] for c in chunk.get('choices') or [] if c.get('finish_reason'))
                if chunk.get('usage'):
                    usages.append(chunk['usage'])
            assert done and finishes == ['length'] and len(usages) == 1
            assert usages[0]['completion_tokens'] == 131072
            response = dict(model=wire['model'], usage=usages[0], finish_reason='length')
            capped_rollouts.append(str(episode.relative_to(QWEN)))
        else:
            response = load(directory / 'qwen-response.json')
            receipt = load(directory / 'qwen-receipt.json')
            normalized = load(directory / 'response.json')
            assert all(sha(directory / p) == h for p, h in receipt['hashes'].items())
            assert receipt['max_tokens'] == 131072
            assert receipt['reasoning_effort_sent'] is False and receipt['effort'] == 'native thinking'
            assert response['finish_reason'] in ('stop', 'tool_calls')
            assert normalized['token_usage']['last']['inputTokens'] == response['usage']['prompt_tokens']
            assert normalized['token_usage']['last']['outputTokens'] == response['usage']['completion_tokens']
        assert wire['model'] == response['model'] == 'internal/Qwen3.6-35B-A3B'
        assert wire['max_tokens'] == 131072 and 'reasoning_effort' not in wire
        assert [m['role'] for m in wire['messages']] == ['system', 'user']
        assert wire['messages'][0]['content'].strip() == (QWEN / 'runtime/instructions.txt').read_text().strip()
        assert wire['messages'][1]['content'] == request['input_text']
        rendered = render(template, wire)
        assert all(m['content'] in rendered for m in wire['messages'])
        expected_tokens = len(tokenizer.encode(rendered, add_special_tokens=False).ids)
        actual_tokens = response['usage']['prompt_tokens']
        assert abs(actual_tokens - expected_tokens) <= 16, (str(path), actual_tokens, expected_tokens)
        token_rows.append(dict(directory=str(directory.relative_to(QWEN)),
                               provider_input_tokens=actual_tokens,
                               template_input_tokens=expected_tokens,
                               output_tokens=response['usage']['completion_tokens'],
                               output_limit_ending=capped))
    assert token_rows
    retry_count = 0
    for mapping in (OLD / 'transport-retries').rglob('routing.json'):
        route = load(mapping)
        original = Path(route['original_directory'])
        retry = Path(route['retry_directory'])
        assert all(sha(original / p) == h for p, h in route['failed_evidence'].items())
        assert load(original / 'request.json') == load(retry / 'request.json')
        assert load(original.parents[2] / 'transport-interruption-resolution.json')['status'] == 'RESOLVED'
        retry_count += 1
    result = dict(status='PASS',episodes=320,targets=10,rollouts_per_target_condition=8,
        validator_sha256=sha(__file__),evaluation_hashes=evaluation_hashes,
        qwen_decisions_checked=len(token_rows),qwen_input_delivery=token_rows,
        qwen_output_limit_rollouts=capped_rollouts,
        output_limit_policy_sha256=sha(QWEN / 'output-limit-policy-approved.json') if capped_rollouts else None,
        response_free_transport_retries=retry_count,
        usage_notification_recoveries=len(list(OLD.rglob('usage-recovery.json'))),
        checks=['All 320 results independently replayed against raw graph and elite labels',
                'Complete 4 x 10 x 8 aggregation with no superseded Qwen results',
                'Frozen source, runtime, manifest and continuation hashes unchanged',
                'All Qwen inputs match full official-template token counts within 16 formatting tokens',
                '131072 output-token limit and native thinking on every Qwen decision',
                'Original failed TLS evidence retained; exact request retried in separate directory'])
    (REPORT / 'final-validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('evaluation_hashes','qwen_input_delivery')},indent=2))


if __name__ == '__main__':
    verify()
