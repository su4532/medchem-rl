"""Deliver the frozen controller's exact remaining requests using the instance role."""
import hashlib
import json
from pathlib import Path
import sys
import time
import boto3

prefix=sys.argv[1];bucket,key=prefix.removeprefix('s3://').split('/',1)
s3=boto3.client('s3',region_name='us-east-1')
started=time.time()
def exists(name):
    try:return s3.head_object(Bucket=bucket,Key=key+'/'+name)
    except s3.exceptions.ClientError as exc:
        if exc.response['Error']['Code'] in ['404','NoSuchKey','NotFound']:return None
        raise
while True:
    ready=exists('ready.json')
    if ready and ready['LastModified'].timestamp()>=started:break
    time.sleep(5)
for request in json.loads(Path(__file__).with_name('schedule-requests.json').read_text()):
    body=json.dumps(request,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    job=hashlib.sha256(body).hexdigest()
    if not exists('responses/'+job+'.json'):
        if not exists('queue/'+job+'.json'):
            s3.put_object(Bucket=bucket,Key=key+'/queue/'+job+'.json',Body=body)
        print(json.dumps(dict(event='awaiting',op=request['op'],request_id=job)),flush=True)
        while not exists('responses/'+job+'.json'):
            if exists('failures/'+job+'.json'):raise RuntimeError('Frozen request failed: '+job)
            time.sleep(10)
    print(json.dumps(dict(event='completed',op=request['op'],request_id=job)),flush=True)
