"""Resumable JapanFold prediction submission; credentials never enter artifacts."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
import zipfile

import requests
from pose_contacts_prepare import save

BASE='https://api.japanfold.aiand.com'


def session():
    key=os.environ.get('JAPANFOLD_API_KEY')
    if not key:
        key=Path('/Users/linair23/Desktop/projects/proteins/tfr1/japanfold.key').read_text().strip()
    s=requests.Session()
    s.headers.update({'Authorization':'Bearer '+key,'X-JapanFold-Client':'medchem-contact-benchmark'})
    return s


def content(task):
    # JSON is a YAML subset. SMILES prevents use of crystallographic ligand coordinates.
    return json.dumps({'version':1,'sequences':[
        {'protein':{'id':p['id'],'sequence':p['sequence'],'msa':'empty'}} for p in task['proteins']
    ]+[{'ligand':{'id':'L','smiles':task['ligand']['smiles']}}]})


def prepare(root, limit=None):
    tasks=[json.loads(p.read_text()) for p in sorted((root/'private/tasks').glob('*.json'))]
    index={x['task_id'] for x in json.loads((root/'private/task-index.json').read_text())}
    tasks=[t for t in tasks if t['task_id'] in index]
    mapping={}
    for task in tasks:
        text=content(task);key='fold_'+hashlib.sha256(text.encode()).hexdigest()[:16]
        mapping.setdefault(key,dict(name=key,content=text,task_ids=[]))['task_ids'].append(task['task_id'])
    targets=sorted(mapping.values(),key=lambda x:(len(x['content']),x['name']))
    save(root/'fold-targets.private.json',targets)
    if limit:targets=targets[:limit]
    return targets


def submit(root, name, limit=None, exclude_submitted=False):
    targets=prepare(root,limit)
    if exclude_submitted:
        sent=set()
        for p in (root/'fold-jobs').glob('*/request.json'):
            if (p.parent/'receipt.json').exists():sent.update(x['name'] for x in json.loads(p.read_text())['targets'])
        targets=[t for t in targets if t['name'] not in sent]
    if not targets: print('No unsubmitted fold targets');return
    directory=root/'fold-jobs'/name;directory.mkdir(parents=True,exist_ok=True)
    request=dict(model='esmfold2',name='medchem-contacts-'+name,
        params=dict(use_msa_server=False,fast=False,recycling_steps=10,sampling_steps=100,
                    diffusion_samples=1,output_format='cif',seed=20261115,write_pae=True),
        targets=[{k:t[k] for k in ['name','content']} for t in targets])
    if (directory/'request.json').exists():
        old=json.loads((directory/'request.json').read_text())
        if old!=request: raise ValueError('Refuse changed payload for existing submission')
    else:
        save(directory/'request.json',request)
        save(directory/'submission.json',dict(idempotency_key=str(uuid.uuid4()),created_unix=time.time()))
    if (directory/'receipt.json').exists():
        print('Existing job',json.loads((directory/'receipt.json').read_text())['id']);return
    info=json.loads((directory/'submission.json').read_text())
    if time.time()-info['created_unix']>23*3600:raise ValueError('Inspect existing jobs before retry beyond idempotency window')
    s=session()
    response=s.post(BASE+'/v1/predictions',json=request,headers={'Idempotency-Key':info['idempotency_key']},timeout=90)
    body=response.json();save(directory/'submission-response.json',body)
    response.raise_for_status();save(directory/'receipt.json',body)
    accepted=body.get('params',{})
    print(json.dumps({'id':body.get('id'),'status':body.get('status'),'targets':len(targets),'accepted_params':accepted,'warnings':body.get('warnings')}),flush=True)
    if accepted.get('use_msa_server') is not False or accepted.get('fast') is not False:
        raise ValueError('MSA/numerical mode not confirmed in accepted settings')


def poll(root,name,wait=45):
    d=root/'fold-jobs'/name; receipt=json.loads((d/'receipt.json').read_text());s=session()
    response=s.get(BASE+'/v1/jobs/'+receipt['id'],params={'wait':wait},timeout=wait+30)
    response.raise_for_status();body=response.json();save(d/'status.json',body)
    print(json.dumps({k:body.get(k) for k in ['id','status','progress','queue','warnings','error','partial','wait_refused']}),flush=True)
    if body['status']=='succeeded':
        r=s.get(BASE+'/v1/jobs/'+receipt['id']+'/results',timeout=90);r.raise_for_status();save(d/'results.json',r.json())
        if not (d/'archive.zip').exists():
            r=s.get(BASE+'/v1/jobs/'+receipt['id']+'/archive',timeout=120);r.raise_for_status();(d/'archive.zip').write_bytes(r.content)
        with zipfile.ZipFile(d/'archive.zip') as z:
            for n in z.namelist():
                if Path(n).is_absolute() or '..' in Path(n).parts:raise ValueError('Unsafe archive member')
            z.extractall(d/'artifacts')
    return body


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','submit','poll']);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--name',default='pilot');p.add_argument('--limit',type=int);p.add_argument('--exclude-submitted',action='store_true');p.add_argument('--wait',type=int,default=45)
    a=p.parse_args();root=a.output.resolve()
    if a.command=='prepare':print(len(prepare(root,a.limit)))
    elif a.command=='submit':submit(root,a.name,a.limit,a.exclude_submitted)
    else:poll(root,a.name,a.wait)
