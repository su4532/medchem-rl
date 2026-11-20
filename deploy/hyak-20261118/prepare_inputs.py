"""Materialize deployment inputs from existing corpus; never resume old runs."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise RuntimeError('Refusing to replace differing generated input: ' + str(path))
        return
    temp = path.with_suffix(path.suffix + '.preparing')
    temp.write_bytes(raw)
    temp.replace(path)


def relocate(value, source, target):
    if isinstance(value, str):
        return value.replace(source + '/', str(target) + '/')
    if isinstance(value, list):
        return [relocate(v, source, target) for v in value]
    if isinstance(value, dict):
        return {relocate(k, source, target): relocate(v, source, target) for k, v in value.items()}
    return value


def prepare(root, require_slurm=True):
    if require_slurm and not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run input preparation in a Slurm allocation')
    root = Path(root).resolve()
    deployment = root / 'deploy/hyak-20261118'
    spec = json.loads((deployment / 'input-spec.json').read_text())
    source = spec['source_root']
    materialized = []
    for item in spec['derived_environments']:
        parent = root / item['parent']
        if digest(parent) != item['parent_sha256']:
            raise RuntimeError('Existing Hyak corpus hash mismatch: ' + item['parent'])
        data = json.loads(parent.read_text())
        if data['schema_version'] != '1.0':
            raise RuntimeError('Unexpected source schema')
        data['starts'] = item['starts']
        dest = root / item['destination']
        save(dest, data)
        if digest(dest) != item['sha256']:
            raise RuntimeError('Regenerated environment differs from local input')
        materialized.append(item['destination'])
    for item in spec['manifests']:
        value = relocate(item['value'], source, root)
        # These are fresh input-only copies, not relocated run configurations.
        save(root / item['destination'], value)
        for row in value.get('environments', {}).values():
            if digest(row['path']) != row['sha256']:
                raise RuntimeError('Manifest input mismatch: ' + row['path'])
        materialized.append(item['destination'])
    for item in spec['relocated_json']:
        save(root / item['destination'], relocate(item['value'], source, root))
        materialized.append(item['destination'])
    report = dict(status='PASS', schema='1.0', derived_environments=len(spec['derived_environments']),
                  manifests=len(spec['manifests']), original_corpus_modified=False,
                  files=materialized, slurm_job_id=os.environ.get('SLURM_JOB_ID'))
    (deployment / 'preparation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'files'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    prepare(args.root)
