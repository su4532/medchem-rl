"""Download the finished snapshot and verify every file before installing results."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import concurrent.futures
import time
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    receipts = json.loads((ROOT/'operations/snapshot-receipts.json').read_text())
    receipt = next(x for x in receipts['snapshots'] if x['label'] == 'final-v3')
    artifacts = ROOT/'artifacts'
    artifacts.mkdir(exist_ok=True)
    archive = artifacts/'medchem-final-v3-snapshot.tar.gz'
    env = dict(os.environ, AWS_REGION='us-east-1', AWS_DEFAULT_REGION='us-east-1', AWS_PAGER='')
    # Bounded range requests avoid the local CLI's failing CRT bulk transfer.
    parts = artifacts/'download-parts'
    parts.mkdir(exist_ok=True)
    uri = urlparse(receipt['s3_uri'])
    chunk_size = 32 * 1024 * 1024

    def fetch(index):
        start = index * chunk_size
        end = min(start + chunk_size, receipt['bytes']) - 1
        path = parts/f'{index:04d}.part'
        if path.exists() and path.stat().st_size == end-start+1:
            return path
        temporary = path.with_suffix('.partial')
        for attempt in range(3):
            result = subprocess.run(['aws', 's3api', 'get-object', '--bucket', uri.netloc,
                '--key', uri.path.lstrip('/'), '--range', f'bytes={start}-{end}',
                '--cli-connect-timeout', '15', '--cli-read-timeout', '60', str(temporary)],
                env=env, capture_output=True, text=True, timeout=180)
            if result.returncode == 0 and temporary.stat().st_size == end-start+1:
                temporary.replace(path)
                return path
            if attempt == 2:
                raise RuntimeError(result.stderr)
            time.sleep(2)
    count = (receipt['bytes'] + chunk_size - 1) // chunk_size
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for completed, _ in enumerate(pool.map(fetch, range(count)), 1):
            if completed % 4 == 0 or completed == count:
                print(f'Downloaded {completed}/{count} verified-size ranges.', flush=True)
    with archive.open('wb') as output:
        for index in range(count):
            with (parts/f'{index:04d}.part').open('rb') as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b''):
                    output.write(chunk)
    assert archive.stat().st_size == receipt['bytes']
    assert digest(archive) == receipt['sha256']
    print('Archive checksum verified.', flush=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    extracted = artifacts/('snapshot-'+stamp)
    extracted.mkdir()
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar.getmembers():
            assert member.isfile() or member.isdir(), member.name
            (extracted/member.name).resolve().relative_to(extracted.resolve())
        tar.extractall(extracted, filter='data')
    manifest = json.loads((extracted/'SNAPSHOT_MANIFEST.json').read_text())
    actual = {str(p.relative_to(extracted)) for p in extracted.rglob('*') if p.is_file()}
    assert actual == set(manifest['files']) | {'SNAPSHOT_MANIFEST.json'}
    for name, expected in manifest['files'].items():
        path = extracted/name
        assert path.stat().st_size == expected['bytes'], name
        assert digest(path) == expected['sha256'], name
    lifecycle = json.loads((ROOT/'aws-run.json').read_text())
    for name, checksum in lifecycle['files'].items():
        assert digest(ROOT.parent/name) == digest(extracted/name) == checksum, name
    report = json.loads((extracted/'results/report.json').read_text())
    assert report['status'] == 'complete' and report['audited_episodes'] == 400
    assert report['optimizer_updates'] == 5
    assert digest(extracted/'results/final-adapter/adapter_model.safetensors') == receipts['verification']['adapter_file_sha256']
    previous = ROOT/'operations'/('progress-results-before-snapshot-'+stamp)
    if (ROOT/'results').exists():
        (ROOT/'results').rename(previous)
    (extracted/'results').rename(ROOT/'results')
    local = dict(status='verified', verified_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 archive_sha256=receipt['sha256'], verified_files=len(manifest['files']),
                 results_directory=str(ROOT/'results'), preserved_progress_directory=str(previous),
                 frozen_snapshot_directory=str(extracted))
    (ROOT/'operations/local-snapshot-verification.json').write_text(json.dumps(local, indent=2)+'\n')
    print(json.dumps(local), flush=True)


if __name__ == '__main__':
    main()
