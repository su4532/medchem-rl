"""Explicit recovery of reviewed, unanswered HTTP 502 requests.

The frozen transport is used unchanged in a separate attempt directory. Its
receipts are retained there, then copied into the canonical episode with
documented attempt-number offsets. No previous attempt or answer is replaced.
"""
import argparse
import copy
import json
from pathlib import Path
import shutil
import time

from benchmark import digest, save
import memory_benchmark as b
from frontier_qwen_stream import audit, stream_payload
from frontier_replicate_stream import call


def review(root, prefix):
    if Path(str(prefix) + '.response.json').exists():
        raise ValueError('An existing answer must never be resampled')
    if Path(str(prefix) + '.failure.json').exists():
        raise ValueError('A scored model failure must never be resampled')
    request_path = Path(str(prefix) + '.request.json')
    request = json.loads(request_path.read_text())
    assert request['model'] == b.ext.QWEN
    expected = stream_payload(request, root / 'runtime')
    receipts = sorted(prefix.parent.glob(prefix.name + '.attempt-*.receipt.json'))
    assert receipts
    entries = []
    for path in receipts:
        r = json.loads(path.read_text())
        stem = str(path).removesuffix('.receipt.json')
        raw = Path(stem + '.raw.json')
        wire = Path(stem + '.wire.json')
        assert r['status_code'] == 502 and r['streaming'] is True
        assert r['first_chunk_seconds'] is None
        assert not Path(stem + '.sse').exists()
        assert digest(raw) == r['raw_sha256']
        assert digest(wire) == r['wire_sha256']
        assert json.loads(wire.read_text()) == expected
        body = raw.read_text()
        assert '<title>502 Proxy Error</title>' in body
        assert 'Error reading from remote server' in body
        entries.append(dict(attempt=r['attempt'], hashes={str(p): digest(p) for p in [path, raw, wire]}))
    return request, entries


def recover(root, prefix, operation):
    b.check()
    assert (root / 'PAUSE_REQUESTED').exists()
    request, entries = review(root, prefix)
    operation.mkdir(parents=True, exist_ok=True)
    retry = operation / prefix.name
    review_path = operation / 'review.json'
    evidence = dict(cause='HTTP 502 proxy failure before any response stream',
                    canonical_prefix=str(prefix), request_sha256=digest(Path(str(prefix) + '.request.json')),
                    previous_attempts=entries, code_sha256=digest(__file__),
                    unchanged_request=True, completed_answers_resampled=False)
    if review_path.exists():
        assert json.loads(review_path.read_text()) == evidence
    else:
        save(review_path, evidence)
    save(Path(str(retry) + '.request.json'), request)
    rec = call(root, request, retry)
    audit(root, retry, request, rec)
    offset = max(e['attempt'] for e in entries) + 1
    adopted_files = []
    for src in sorted(operation.glob(prefix.name + '.attempt-*')):
        number, suffix = src.name.split('.attempt-')[1].split('.', 1)
        dest = Path(str(prefix) + f'.attempt-{int(number) + offset}.' + suffix)
        if suffix == 'receipt.json':
            value = json.loads(src.read_text())
            value['attempt'] += offset
            if dest.exists():
                assert json.loads(dest.read_text()) == value
            else:
                save(dest, value)
        elif dest.exists():
            assert digest(dest) == digest(src)
        else:
            shutil.copy2(src, dest)
        adopted_files.append(dict(source=str(src), source_sha256=digest(src),
                                  destination=str(dest), destination_sha256=digest(dest)))
    canonical = copy.deepcopy(rec)
    canonical['transport']['attempt'] += offset
    audit(root, prefix, request, canonical)
    save(operation / 'adoption.json', dict(unix=time.time(), attempt_offset=offset,
         mapping=adopted_files, normalized_source_sha256=digest(Path(str(retry) + '.response.json')),
         transport_metadata_changed=['attempt number only'], scientific_settings_changed=False))
    save(Path(str(prefix) + '.response.json'), canonical)
    print(json.dumps(dict(status='recovered', canonical_prefix=str(prefix),
                          successful_attempt=canonical['transport']['attempt'],
                          prior_unanswered_attempts=len(entries), tools=canonical['transport']['tool_events'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--prefix', type=Path, required=True)
    p.add_argument('--operation', type=Path, required=True)
    a = p.parse_args()
    recover(a.root.resolve(), a.prefix.resolve(), a.operation.resolve())
