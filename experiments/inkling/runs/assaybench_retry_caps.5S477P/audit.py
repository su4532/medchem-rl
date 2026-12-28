"""Check the paired continuation, producing aggregate counts with no model calls."""
import csv, datetime, gzip, hashlib, json, statistics, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
old=ROOT.parent/'assaybench_more.xPqaeS'
def read(p):return json.loads(p.read_text())
def load(p):return json.loads(gzip.decompress(p.read_bytes()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,rows):
    if not rows:return
    path=ROOT/name
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
plan=read(ROOT/'plan.json')
assert plan['parent_plan']==sha(old/'plan.json') and plan['parent_results']==sha(old/'results.json')
prefix=Path('2462/unrestricted/rl300')
changed={prefix/'real'/f'{k:02}' for k in [8,9,10]}|{prefix/'hidden'/'10'}
requests=set()
returned=set()
for e in (ROOT/'events.jsonl').read_text().splitlines():
    x=json.loads(e)
    if x['action'] in ('sample','return'):
        key=(x['turn'],x['attempt'])
        if x['action']=='sample':
            assert key not in requests
            requests.add(key)
        else:
            assert key in requests
            returned.add(key)
assert len(requests)<=6
attempts=[]
changes=[]
files=list((ROOT/'results').glob('*/*/*/*/*/decision.json'))
for d in sorted(files):
    tag=d.parent.relative_to(ROOT/'results')
    earlier=old/'results'/tag
    now=read(d)
    before=read(earlier/'decision.json')
    if tag not in changed:assert now==before
    if tag in changed:
        changes.append(dict(feedback=now['arm'],round=now['turn'],new_draws=sum(t==str(tag) for t,j in requests),
            first_stop=now['attempts'][0]['stop'],final_stop=now['attempts'][-1]['stop'],
            old_measured=before['measured'],new_measured=now['measured'],
            old_new_hits=before['new_hits'],new_hits=now['new_hits'],
            old_cumulative_hits=before['summary']['hits'],new_cumulative_hits=now['summary']['hits']))
    for j,a in enumerate(now['attempts']):
        sub=d.parent/str(j)
        prior=earlier/str(j)
        fresh=(str(tag),j) in requests
        req=load(sub/'request.json.gz')
        sample=load(sub/'sample.json.gz')
        identical=(prior/'request.json.gz').exists() and req==load(prior/'request.json.gz')
        assert fresh!=identical
        if fresh:
            assert tag in changed
            assert (str(tag),j) in returned
        else:assert sample==load(prior/'sample.json.gz')
        if j==0:
            seq=sample['sequences'][0]
            cutoff=seq['stop_reason']=='length' and 200004 not in seq['tokens']
            assert len(now['attempts'])==1+int(cutoff)
        attempts.append(dict(path=str(tag),draw=j+1,origin='fresh' if fresh else 'cache',stop=a['stop'],tokens=a['tokens'],request_hash=a['request']))
assert sum(r['origin']=='fresh' for r in attempts)<=len(returned)
print('Validated',len(files),'decisions,',len(attempts),'draws,',len(returned),'new responses,',len(requests-returned),'pending')
for row in changes:print(row)
if '--final' in sys.argv:
    assert len(files)==152 and len(changes)==4
    assert requests==returned=={(r['path'],r['draw']-1) for r in attempts if r['origin']=='fresh'}
    assert (str(prefix/'real'/'08'),1) in requests and (str(prefix/'hidden'/'10'),1) in requests
    s=read(ROOT/'status.json')
    assert s['state']=='Verified'
    assert s['all']['retries']+len(files)==len(attempts)
    assert s['by_sampler']['reference']==read(old/'status.json')['by_sampler']['reference']
    save('draw-origins.csv',attempts)
    save('affected-rounds.csv',changes)
    print('Matched replay verified. Filtered sampler unchanged.')
