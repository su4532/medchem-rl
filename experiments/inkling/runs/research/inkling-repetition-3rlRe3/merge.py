"""Produce the provisional screening ledger, with a separate set of independent discovery batches."""
import json,glob,datetime,re
from pathlib import Path
from collections import defaultdict,Counter
def norm(i):
    i=i.strip().lower().replace('arxiv:','arx_').replace('https://doi.org/','doi:')
    i=i if not i.startswith('10.') else 'doi:'+i
    if i.startswith('doi:10.48550/arxiv.'):i=i.replace('doi:10.48550/arxiv.','arx_')
    return i
alias={'xu-2022-learning-to-break-the-loop':'arx_2206.02369','arx_2511.00536':'doi:10.18653/v1/2025.emnlp-main.1705','arx_2501.12948':'doi:10.1038/s41586-025-09422-z','pipis-wait-wait-wait-2026':'arx_2512.12895','holtzman-2020-curious-case-neural-text-degeneration':'arx_1904.09751','li-2023-repetition-in-repetition-out':'arx_2310.10226'}
def canon(i):
    return alias.get(norm(i),norm(i))
def dump(name,obj):
    Path(name).write_text(json.dumps(obj,indent=1,ensure_ascii=False)+'\n')
def write(name,data):
    Path(name).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in data))
index={}
def rec(i):
    cid=canon(i)
    if cid not in index:index[cid]=dict(canonical_id=cid,aliases=[],title='',discovered_by=[],evidence_records=[],classification='screened')
    r=index[cid]
    if i!=cid and i not in r['aliases']:r['aliases'].append(i)
    return r
for f in sorted(glob.glob('round-*/*/ledger.json')):
    d=json.load(open(f))
    if isinstance(d,dict):d=d.get('papers',[])
    for x in d:
        if not isinstance(x,dict) or not x.get('canonical_id'):continue
        r=rec(x['canonical_id'])
        if x.get('title'):r['title']=x['title']
        for a in x.get('aliases',[]):
            if a not in r['aliases']:r['aliases'].append(a)
        r['evidence_records'].append([f,x.get('classification','')])
records=[]
seen=set()
for f in sorted(glob.glob('round-*/*/*searches*.jsonl')):
 for x in map(json.loads,open(f)):
    id=x['search_id']
    assert id not in seen,id
    seen.add(id)
    for k in ['screened_ids','relevant_ids','core_ids','contextual_ids']:
        if k in x:x[k]=sorted(set(canon(y) for y in x[k]))
    assert set(x['relevant_ids'])<=set(x['screened_ids']),id
    x['screened_count']=len(x['screened_ids'])
    x['original_file']=f
    x['timestamp']=str(x.get('timestamp','')).replace(' UTC','+00:00').replace('Z','+00:00')
    for i in x['screened_ids']:
        r=rec(i)
        r['discovered_by'].append(id)
        if i in x['relevant_ids']: r['classification']='candidate'
    x['valid']=id not in ('fch-22','fix-26','fix-27','size-20','crit-02') and not re.search('rate limit exceeded|retrieval failure|failed retrieval',x.get('notes',''),re.I)
    if id=='crit-audit-13' and '(no matches found)' in x['notes']:
        x['valid']=True
        x['review_note']='Successful zero-match full-text grep on an existing document.'
    x['incidence_eligible']=bool(x['valid'] and x.get('search_phase','').startswith('independent') and id not in ('lead-1-1','lead-1-2','lead-1-6','crit-06','crit-18','crit-22') and '--from s_' not in x['query'])
    records.append(x)
def time(x):
    try:return datetime.datetime.fromisoformat(x['timestamp']).timestamp()
    except ValueError:return 2e10
records.sort(key=time)
valid=[x for x in records if x['valid']]
blind=[x for x in records if x['incidence_eligible']]
write('all-batches.jsonl',records)
write('searches.jsonl',valid)
write('round-1/discovery.jsonl',blind)
for data in [records,valid,blind]:
    print('batches',len(data),'screened',len(set(y for x in data for y in x['screened_ids'])),'provisional',len(set(y for x in data for y in x['relevant_ids'])),Counter(x['method'] for x in data))
print('failed',[x['search_id'] for x in records if not x['valid']])
print('missing timestamp',[x['search_id'] for x in records if time(x)>1e10])
studies=['arx_2512.12895','arx_2601.05693','arx_2611.06095','arx_2612.19633','arx_2611.20419','arx_2610.24715']
for k in studies:rec(k)['classification']='included core (indirect for Inkling)'
print([(k,index[k]['title'][:48]) for k in studies])
dump('ledger.json',list(index.values()))
claims=[]
for file in sorted(glob.glob('round-*/*/claims.json')):
    z=json.load(open(file))
    if isinstance(z,dict):z=z.get('claims',[])
    for r in z:
        if isinstance(r,dict):claims.append({**r,'source_file':file})
dump('claims.json',claims)
