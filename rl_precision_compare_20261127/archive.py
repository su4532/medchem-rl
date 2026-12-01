"""Durable archive with full streamed S3 read-back verification."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile
from urllib.parse import urlparse
import boto3

root=Path(__file__).resolve().parent
prefix=urlparse(sys.argv[1])
archive=root/'snapshot.tar.gz'
with tarfile.open(archive,'w:gz') as handle:
    for name in ['results','source','saved-group','compare.py','run.sh','archive.py','source-checksums.json','input-checksums.json']:
        handle.add(root/name,arcname=name)
def checksum(handle):
    h=hashlib.sha256()
    for chunk in iter(lambda:handle.read(8*1024*1024),b''):
        h.update(chunk)
    return h.hexdigest()
with archive.open('rb') as handle: expected=checksum(handle)
s3=boto3.client('s3',region_name='us-east-1')
key=prefix.path.strip('/')+'/snapshot.tar.gz'
s3.upload_file(str(archive),prefix.netloc,key)
body=s3.get_object(Bucket=prefix.netloc,Key=key)['Body']
actual=checksum(body)
body.close()
assert actual==expected
receipt=dict(sha256=expected,bytes=archive.stat().st_size,s3_uri=sys.argv[1]+'/snapshot.tar.gz',full_readback_verified=True)
(root/'archive-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
s3.upload_file(str(root/'archive-receipt.json'),prefix.netloc,prefix.path.strip('/')+'/archive-receipt.json')
print(json.dumps(receipt),flush=True)
