"""Save a self-contained branch result and verify its entire S3 readback."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parent
prefix = sys.argv[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


paths = [p for name in ('source', 'results') for p in (ROOT / name).rglob('*')
         if p.is_file() and '__pycache__' not in p.parts and 'checkpoint.previous' not in p.parts
         and not p.name.startswith(('archive', 'latest-checkpoint'))]
paths += [ROOT / n for n in ('train_pair.py', 'analyze_pair.py', 'analysis_helpers.py', 'archive.py',
          'run.sh', 'monitor.py', 'test_pair.py', 'protocol.json', 'initial-checksums.json',
          'frozen-source-checksums.json', 'baseline-100.json', 'evaluation-request.json')]
manifest = {str(p.relative_to(ROOT)): dict(bytes=p.stat().st_size, sha256=digest(p)) for p in paths}
manifest_path = ROOT / 'SNAPSHOT_MANIFEST.json'
manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
archive = ROOT / 'snapshot.tar.gz'
with tarfile.open(archive, 'w:gz', compresslevel=1) as tar:
    for path in paths + [manifest_path]:
        tar.add(path, arcname=str(path.relative_to(ROOT)))
sha = digest(archive)
uri = prefix + '/artifacts/snapshot.tar.gz'
subprocess.run(['aws', 's3', 'cp', str(archive), uri, '--only-show-errors'], check=True)
h = hashlib.sha256()
with subprocess.Popen(['aws', 's3', 'cp', uri, '-', '--only-show-errors'], stdout=subprocess.PIPE) as process:
    for block in iter(lambda: process.stdout.read(8 * 1024 * 1024), b''):
        h.update(block)
    assert process.wait() == 0
assert h.hexdigest() == sha
receipt = dict(status='verified', s3_uri=uri, sha256=sha, bytes=archive.stat().st_size,
               files=len(manifest), full_s3_readback_verified=True)
path = ROOT / 'snapshot-receipt.json'
path.write_text(json.dumps(receipt, indent=2) + '\n')
subprocess.run(['aws', 's3', 'cp', str(path), prefix + '/artifacts/snapshot-receipt.json', '--only-show-errors'], check=True)
print(json.dumps(receipt), flush=True)
