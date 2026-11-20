"""Additional offline audit, including the final response of failed episodes.

This does not change frozen inference or scoring. The frozen report's replay
short-circuits on an existing failure marker, so this independent pass verifies
the failed answer and its classification as well as every successful decision.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
from pathlib import Path

from benchmark import digest, save
import memory_benchmark as b
import frontier_extension_report as evidence


def audit_http_recoveries():
    recoveries = []
    for review_path in b.ROOT.glob('operations/http-502-resume-*/request-retry/review.json'):
        review = json.loads(review_path.read_text())
        adoption = json.loads(review_path.with_name('adoption.json').read_text())
        prefix = Path(review['canonical_prefix'])
        assert digest(Path(str(prefix) + '.request.json')) == review['request_sha256']
        for entry in review['previous_attempts']:
            for path, expected in entry['hashes'].items():
                assert digest(path) == expected
            stem = str(prefix) + f".attempt-{entry['attempt']}"
            receipt = json.loads(Path(stem + '.receipt.json').read_text())
            assert receipt['status_code'] == 502 and receipt['first_chunk_seconds'] is None
            assert not Path(stem + '.sse').exists()
            assert '<title>502 Proxy Error</title>' in Path(stem + '.raw.json').read_text()
        for item in adoption['mapping']:
            assert digest(item['source']) == item['source_sha256']
            assert digest(item['destination']) == item['destination_sha256']
            if item['source'].endswith('.receipt.json'):
                expected = json.loads(Path(item['source']).read_text())
                expected['attempt'] += adoption['attempt_offset']
                assert expected == json.loads(Path(item['destination']).read_text())
            else:
                assert item['source_sha256'] == item['destination_sha256']
        source = review_path.parent / (prefix.name + '.response.json')
        assert digest(source) == adoption['normalized_source_sha256']
        expected = copy.deepcopy(json.loads(source.read_text()))
        expected['transport']['attempt'] += adoption['attempt_offset']
        assert expected == json.loads(Path(str(prefix) + '.response.json').read_text())
        recoveries.append(dict(review=str(review_path), prior_unanswered_attempts=len(review['previous_attempts']),
                               successful_attempt=expected['transport']['attempt']))
    return recoveries


def audit(completed_only=False):
    b.check()
    from memory_benchmark_reconnect_review import install
    install()
    evidence.create_episode = b.ContextEpisode
    evidence.step_request = b.step_request
    counts = collections.Counter()
    failures = []
    inputs = []
    for rep, row, arm, model, effort in b.jobs():
        root = b.ROOT / f'replicate-{rep}'
        path = root / 'runs' / arm / row['environment_id']
        evaluation = path / 'evaluation.private.json'
        if not evaluation.exists():
            if completed_only:
                continue
            raise ValueError(f'Missing completed episode: {evaluation}')
        result = evidence.replay((str(root), row['environment_id'], row, arm, model, effort))
        counts['episodes'] += 1
        counts['responses'] += result['responses']
        counts['model_failures'] += result['record']['model_failed']
        counts['tool_events'] += 0  # response_record rejects any nonzero value.
        inputs.append({'path': str(evaluation), 'sha256': digest(evaluation)})
        if result['record']['model_failed']:
            saved = json.loads(evaluation.read_text())
            failures.append({'replicate': rep, 'arm': arm, 'environment': row['environment_id'],
                             'failure': saved['failure']})
    if not completed_only:
        assert counts['episodes'] == len(b.jobs())
    recoveries = audit_http_recoveries()
    preserved = set()
    hash_checks = 0
    for checkpoint in b.ROOT.glob('operations/*/checkpoint-evidence.json'):
        for relative, expected in json.loads(checkpoint.read_text())['hashes'].items():
            assert digest(b.ROOT / relative) == expected, relative
            preserved.add(relative)
            hash_checks += 1
    value = dict(status='PASS', coverage='completed episodes only' if completed_only else 'all planned episodes',
                 network_calls=0, **counts, failures=failures, evaluated_inputs=inputs,
                 reviewed_http_recoveries=recoveries,
                 checkpoint_records_preserved=len(preserved), checkpoint_hash_checks=hash_checks,
                 codex_notice_amendment_sha256=(digest(b.ROOT/'operations/codex-notice-resume-1/amendment.json')
                     if (b.ROOT/'operations/codex-notice-resume-1/amendment.json').exists() else None),
                 codex_reconnect_amendment_sha256=(digest(b.ROOT/'operations/codex-reconnect-resume-2/amendment.json')
                     if (b.ROOT/'operations/codex-reconnect-resume-2/amendment.json').exists() else None),
                 audit_code_sha256=digest(__file__),
                 replay_code_sha256=digest(Path(evidence.__file__)),
                 scope='Exact public prompts, raw responses including failed answers, normalization, tool absence, failure classification, transitions, terminal evaluations, and absence of transactions after termination.')
    name = 'partial-evidence-audit.json' if completed_only else 'complete-evidence-audit.json'
    save(b.ROOT / name, value)
    print(json.dumps({k: v for k, v in value.items() if k not in ['failures', 'evaluated_inputs']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--completed-only', action='store_true')
    args = parser.parse_args()
    audit(args.completed_only)
