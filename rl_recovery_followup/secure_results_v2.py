"""Save a hashed complete snapshot, then verify its S3 full-object readback."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

root=Path(__file__).resolve().parent
prefix=sys.argv[1]
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
paths=sorted(p for name in ('source','source_v2','results','training','original-adapter')
             for p in (root/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts
             and p.name!='archive.log')
paths += [root/n for n in ('source-checksums.json','parent-checksums.json','run_aws.sh','secure_results.py','run_aws_v2.sh','secure_results_v2.py','source-checksums-v2.json')]
paths=sorted(set(paths)|{root/name for name in json.loads((root/'source-checksums-v2.json').read_text())})
manifest={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=digest(p)) for p in paths}
(root/'SNAPSHOT_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
archive=root/'snapshot-v2.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
    for p in paths+[root/'SNAPSHOT_MANIFEST.json']:tar.add(p,arcname=str(p.relative_to(root)))
sha=digest(archive);uri=prefix+'/artifacts/snapshot-v2.tar.gz'
subprocess.run(['aws','s3','cp',str(archive),uri,'--only-show-errors'],check=True)
h=hashlib.sha256()
with subprocess.Popen(['aws','s3','cp',uri,'-','--only-show-errors'],stdout=subprocess.PIPE) as p:
    for b in iter(lambda:p.stdout.read(8*1024*1024),b''):h.update(b)
    assert p.wait()==0
assert h.hexdigest()==sha
receipt=dict(status='verified',s3_uri=uri,sha256=sha,bytes=archive.stat().st_size,
             files=len(manifest),full_s3_readback_verified=True)
path=root/'snapshot-receipt-v2.json';path.write_text(json.dumps(receipt,indent=2)+'\n')
subprocess.run(['aws','s3','cp',str(path),prefix+'/artifacts/snapshot-receipt-v2.json','--only-show-errors'],check=True)
print(json.dumps(receipt))
