"""Durable S3 requests to the task-scoped GPU; no credentials copied to workers."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parent


def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)


class GPU:
    def __init__(self,prefix):
        self.prefix=prefix
        self.bucket,self.key=prefix.removeprefix('s3://').split('/',1)
        self.env=dict(os.environ,AWS_REGION='us-east-1',AWS_DEFAULT_REGION='us-east-1',AWS_PAGER='')
        self.local=ROOT/'requests';self.local.mkdir(exist_ok=True)

    def aws(self,*args,check=True):
        p=subprocess.run(['aws',*args],env=self.env,text=True,capture_output=True,timeout=180)
        if check and p.returncode:raise RuntimeError(p.stderr)
        return p

    def exists(self,key):
        p=self.aws('s3api','head-object','--bucket',self.bucket,'--key',self.key+'/'+key,check=False)
        if p.returncode and not any(s in p.stderr for s in ['404','Not Found','NotFound','NoSuchKey']):raise RuntimeError(p.stderr)
        return p.returncode==0

    def ready(self):
        deadline=time.monotonic()+3600
        while not self.exists('ready.json'):
            if time.monotonic()>deadline:raise TimeoutError('GPU worker did not become ready')
            time.sleep(10)

    def request(self,body):
        key=hashlib.sha256(canonical(body).encode()).hexdigest()
        folder=self.local/key;folder.mkdir(exist_ok=True)
        response=folder/'response.json'
        if response.exists():return json.loads(response.read_text())
        request=folder/'request.json';request.write_text(canonical(body)+'\n')
        self.aws('s3','cp',str(request),self.prefix+'/queue/'+key+'.json','--only-show-errors')
        started=time.monotonic();cycles=0
        while not self.exists('responses/'+key+'.json'):
            cycles+=1
            if cycles%3==0 and self.exists('failures/'+key+'.json'):
                failure=self.aws('s3','cp',self.prefix+'/failures/'+key+'.json','-','--only-show-errors').stdout
                raise RuntimeError('GPU request failed: '+failure)
            if time.monotonic()-started>35*3600:raise TimeoutError('GPU request remains incomplete; preserved request ID '+key)
            time.sleep(8)
        self.aws('s3','cp',self.prefix+'/responses/'+key+'.json',str(response),'--only-show-errors')
        return json.loads(response.read_text())

    def rollouts(self,items,adapter,contract,strategy):
        outputs=[]
        for offset in range(0,len(items),8):
            request=dict(op='rollout',items=items[offset:offset+8],adapter=adapter,contract=contract,strategy=strategy)
            outputs.extend(self.request(request)['outputs'])
        return outputs
