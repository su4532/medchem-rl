"""Verify snapshot path coverage and prepare the release's final manifests."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write(p, value):
    p.write_text(json.dumps(value, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args(); out = a.out.resolve()
    original = out / 'inventory.original.jsonl'
    if not original.exists():
        original = out / 'inventory.jsonl'
    expected = {json.loads(line)['path'] for line in original.open()}
    included = set(); omitted = {}; duplicates = []
    groups = [json.loads(p.read_text()) for p in sorted(out.glob('*.receipt.json'))]
    for group in groups:
        count = 0
        for item in group['assets']:
            p = out / item['name']
            assert p.stat().st_size == item['bytes'] and sha(p) == item['sha256'], p.name
            if '.manifest.' in p.name:
                with tarfile.open(p, 'r:gz') as t:
                    for member in t:
                        if not member.isfile():
                            continue
                        for line in t.extractfile(member):
                            row = json.loads(line)
                            assert len(row['sha256']) == 64
                            if row['path'] in included:
                                duplicates.append(row['path'])
                            included.add(row['path']); count += 1
        assert count == group['included_files'], group['group']
        omitted.update({r['path']: r['reason'] for r in group['omitted']})
    unresolved = {p: r for p, r in omitted.items() if p not in included}
    missing = expected - included - set(unresolved)
    unexpected = included - expected
    assert not missing and not unexpected and not duplicates, {
        'missing': sorted(missing)[:10], 'unexpected': sorted(unexpected)[:10], 'duplicates': duplicates[:10]}
    summary = {
        'status': 'PASS', 'date': '2026-12-01', 'expected_source_files': len(expected),
        'included_files': len(included), 'explicitly_omitted_files': len(unresolved),
        'unaccounted_files': len(missing), 'duplicate_paths': len(duplicates),
        'groups': len(groups), 'archive_assets': sum(len(g['assets']) for g in groups),
        'archive_bytes': sum(x['bytes'] for g in groups for x in g['assets']),
        'omissions': [{'path': p, 'reason': r} for p, r in sorted(unresolved.items())],
        'resolved_omissions_in_supplements': sorted(set(omitted) & included),
        'verification': 'All selected source paths accounted for; every archive checked against local SHA-256; per-file captured hashes included in manifests. Remote asset digest verification is recorded separately.',
        'new_model_calls': 0, 'new_training_jobs': 0,
    }
    write(out / 'snapshot-summary.json', summary)
    write(out / 'bundle-index.json', {'schema': 1, 'snapshot': 'workspace-20261201',
        'coverage': summary, 'groups': groups})
    with original.open('rb') as src, gzip.open(out/'inventory-full.jsonl.gz', 'wb', compresslevel=1) as dst:
        shutil.copyfileobj(src, dst)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
