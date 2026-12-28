"""Read-only audit of saved Tinker samples. Run from this directory with ../../.venv-tinker/bin/python -B audit.py."""
from pathlib import Path
import csv, gzip, json, itertools, hashlib
import numpy as np
ROOT = Path(__file__).resolve().parent
D = ROOT.parents[1] / 'external_acquisition_check.WwIhiV'

def cycles(ids, min_len=128, copies=8, period_limit=64):
    # A lag-p matching streak of r comparisons represents p+r periodic tokens.
    a = np.asarray(ids, dtype=np.int64)
    for p in range(1, min(period_limit, len(a)//copies)+1):
        threshold = max(min_len, p*copies)
        same = a[p:] == a[:-p]
        edges = np.flatnonzero(np.diff(same.astype(np.int8),prepend=0,append=0)).reshape((-1,2))
        for left, end in edges[edges[:,1]-edges[:,0] >= threshold-p]:
            yield int(left+threshold), int(left), int(end+p), p

def load(path):
    with gzip.open(path,'rt') as f:
        return json.load(f)

def check():
    assert not list(cycles([1,2]*63))
    assert not list(cycles(list(range(20))*7))
    assert not list(cycles(list(range(65))*20))
    assert min(cycles([101]+[1,2]*64+[0]))==(129,1,129,2)
    assert min(cycles(list(range(64))*8))==(512,0,512,64)
    assert min(cycles([0]*128))==(128,0,128,1)
    assert not list(cycles([0]*100+[1]+[0]*100))
    assert not list(cycles(list(range(1024))))
    assert min(cycles([1,2]*512))==(128,0,1024,2)

def main():
    check()
    reference = {(r['experiment'],r['model'],r['feedback'],int(r['round'])): r for r in csv.DictReader(open(D/'exact-runs.csv'))}
    diag = {(r['exp'],r['model'],r['arm'],int(r['turn'])):r for r in csv.DictReader(open(D/'diagnostics.csv'))}
    rows=[]
    for (exp,model,arm,turn), ref in reference.items():
        path=D/exp/model/arm
        resp=load(path/f'{turn:02}-sample.json.gz')
        assert len(resp['sequences'])==1
        seq=resp['sequences'][0]
        ids=seq['tokens']
        n=len(ids)
        lp=np.array(seq['logprobs'])
        assert n==len(lp) and np.isfinite(lp).all()
        req=load(path/f'{turn:02}-request.json.gz')
        prm=req['params']
        prompt=list(itertools.chain.from_iterable(c['tokens'] for c in req['prompt']['chunks']))
        cut=seq['stop_reason']=='length'
        assert n<=prm['max_tokens'] and (not cut or n==prm['max_tokens'])
        assert (set(prm['stop']).isdisjoint(ids[:-1])) and (not cut or ids[-1] not in prm['stop'])
        hits=list(cycles(ids))
        strict=[(a+max(256,8*p),a,b,p) for _,a,b,p in hits if b-a>=max(256,8*p)]
        first_strict=min(strict,default=(0,0,0,0))
        if strict:
            assert first_strict[2]==n
            assert not list(cycles(ids[:first_strict[0]-1],min_len=256)) and list(cycles(ids[:first_strict[0]],min_len=256))
        do=diag[(exp,model,arm,turn)]
        assert bool(hits)==bool(int(ref['exact_run']))
        row=dict(protocol=exp,policy=model,feedback=arm,round=turn,input_tokens=len(prompt),
                 input_periodic=int(any(cycles(prompt))),tokens=n,stop=seq['stop_reason'],
                 before_final=do['cut_before_final'],entries=do['entries'],measured=do['measured'],
                 output_hash=hashlib.sha256(np.asarray(ids,dtype='<i4').tobytes()).hexdigest(),
                 period=0,starts_at=0,flag128_at=0,flag256_at=first_strict[0],span=0,after_flag256=0,
                 pre128_geom='',first128_geom='',last128_geom='',last128_min='',last128_over95='',
                 same_block_in_request='',terminal=0)
        if hits:
            alert=min(hits)[0]
            _,left,right,p=min(hits,key=lambda hit:(hit[1]-hit[2],hit[3]))
            if alert!=left+max(128,p*8):print('earlier flag',model,arm,turn,sorted(hits)[:5],left,p)
            assert (right-left,p,left+1)==tuple(int(ref[k]) for k in ('span','period','first_token'))
            assert right==n and cut
            assert not list(cycles(ids[:alert-1])) and list(cycles(ids[:alert]))
            assert all(ids[t]==ids[t-p] for t in range(left+p,right))
            # Geometric mean of exp(saved chosen-token logprob), not the full-distribution entropy.
            row.update(period=p,starts_at=left+1,flag128_at=alert,span=right-left,after_flag256=n-first_strict[0] if strict else 0,
                       pre128_geom=np.exp(lp[left-128:left].mean()), first128_geom=np.exp(lp[left:left+128].mean()),
                       last128_geom=np.exp(lp[-128:].mean()), last128_min=np.exp(lp[-128:].min()),last128_over95=int((lp[-128:]>np.log(.95)).sum()),
                       same_block_in_request=int(any(prompt[j:j+p]==ids[left:left+p] for j in range(len(prompt)-p+1))),terminal=1)
        rows.append(row)
    with open(ROOT/'calls.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    assert len(rows)==114
    assert all(bool(r['flag256_at'])==bool(r['terminal']) for r in rows)
    for protocol in ['transfer','direct','genentech']:
        sub=[r for r in rows if r['protocol']==protocol]
        print(protocol,len(sub),'different response digests',len(set(r['output_hash'] for r in sub)),'input cycles',sum(r['input_periodic'] for r in sub))
        for policy in ['base','rl300','both']:
            sel=[r for r in sub if policy in ['both',r['policy']]]
            bad=[r for r in sel if r['stop']=='length']
            lo=[r for r in sel if r['terminal']]
            print(policy,'calls',len(sel),'length',len(bad),'pre-final',sum(int(x['before_final']) for x in bad),'cycles',len(lo),'tokens',sum(r['tokens'] for r in sel),'span',sum(r['span'] for r in lo),'after 256 flag',sum(r['after_flag256'] for r in lo),'finished with cycle',sum(r['stop']!='length' for r in lo))
        for row in lo: print(row['policy'],row['feedback'],row['round'],row['period'],row['starts_at'],row['flag256_at'],row['span'],*[round(row[k],7) for k in ['pre128_geom','first128_geom','last128_geom','last128_min','last128_over95','same_block_in_request']])
        if protocol=='genentech':
            for ceiling in [4096,8192,12288,16384,20480,24576,28672,32768]:
                print('ceiling',ceiling,'finished',sum(r['stop']=='stop' and r['tokens']<=ceiling for r in sub),'already flagged at 256',sum(0<r['flag256_at']<=ceiling for r in sub),'responses still generating',sum(r['tokens']>ceiling for r in sub))
            good=[r for r in sub if r['stop']=='stop']
            print('finished',len(good),'nonempty',sum(int(r['measured'])>0 for r in good),'100 entries',sum(int(r['entries'])==100 for r in good),'longest',max(r['tokens'] for r in good))
            print('median paired descriptive scores',*[np.median([r[k] for r in lo]) for k in ['pre128_geom','first128_geom','last128_geom']])
if __name__=='__main__':
    main()
