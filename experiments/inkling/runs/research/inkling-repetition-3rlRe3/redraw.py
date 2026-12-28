"""Look for naturally occurring re-draws after cutoffs, holding the model constant."""
import csv, json, gzip, hashlib
from pathlib import Path
D=Path(__file__).resolve().parents[2]/'external_acquisition_check.WwIhiV'/'genentech'
calls={(r['policy'],r['feedback'],int(r['round'])):r for r in csv.DictReader(open('calls.csv')) if r['protocol']=='genentech'}
rounds={(r['model'],r['feedback'],int(r['round'])):r for r in csv.DictReader(open(D/'rounds.csv'))}
def readpair(key):
    model,arm,i=key
    x=json.load(gzip.open(D/model/arm/f'{i:02}-request.json.gz'))
    seed=x['params'].pop('seed')
    return x,seed,[v for chunk in x['prompt']['chunks'] for v in chunk['tokens']]
def digest(x):
    return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()
results=[]
for key,r in calls.items():
    if r['stop']!='length':continue
    model,arm,i=key
    x,s,a=readpair(key)
    out=dict(policy=model,feedback=arm,cut_round=i,loop=int(r['terminal']),original_seed=s,input_digest=digest(x))
    k=(model,arm,i+1)
    if k in calls:
        y,t,b=readpair(k)
        row=rounds[k]
        assert s!=t and x['params']==y['params'] and x['model']==y['model']
        out.update(next_seed=t,same_tokens=a==b,same_except_seed=x==y,next_stop=row['stop'],next_tokens=row['output_tokens'],new_measurements=row['valid_this_round'],new_hits=row['new_hits'])
        assert (a==b)==(x==y)
        if x!=y:
            print(key,len(a),len(b),'diff tokens',sum(i!=j for i,j in zip(a,b))+abs(len(a)-len(b)))
    results.append(out)
with open('redraw.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=results[0].keys())
    w.writeheader()
    w.writerows(results)
