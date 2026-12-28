"""Recompute within-target leave-one-out weights on every subset of a recorded group."""
import csv, itertools, json, math, statistics as st
from pathlib import Path
root=Path(__file__).parent
groups=json.loads((root/'credits.json').read_text())
results=[]
for g in groups:
    E=g['elite_count']
    vals=[[round(x*E) for x in r] for r in g['returns']]
    assert [(r[0] if r else 0) for r in vals]==g['elite_counts']
    lanes=g['lanes']
    for size in [8,4,2]:
        total=active=active_after=mixed=has_signal=sets=charged_only=0
        squared_error=0.
        mean_adv=[[0.]*len(l) for l in lanes]
        for ids in itertools.combinations(range(8),size):
            sets+=1
            mixed+=int(len({g['elite_counts'][i] for i in ids})>1)
            signal=any_weight=False
            for i in ids:
                for k,(t,old,cost,after) in enumerate(lanes[i]):
                    def ret(j):return vals[j][t] if t<len(vals[j]) else 0
                    a=(ret(i)*(size-1)-sum(ret(j) for j in ids if i!=j))/((size-1)*E)
                    mean_adv[i][k]+=a/math.comb(7,size-1)
                    if size==8:
                        assert abs(a-old)<1e-10 and abs(a-cost-after)<1e-10
                    squared_error+=((a-old)*E)**2
                    total+=1
                    active+=int(a!=0)
                    active_after+=int(abs(a-cost)>1e-10)
                    signal |= a!=0
                    any_weight |= abs(a-cost)>1e-10
            has_signal+=signal
            charged_only+=any_weight and not signal
        assert all(abs(mv-lane[1])<1e-10 for m,l in zip(mean_adv,lanes) for mv,lane in zip(m,l))
        results.append(dict(update=g['update'],target=g['target'],size=size,subsets=sets,mixed_end=mixed,rtg_signal=has_signal,
                            penalty_only=charged_only,turns=total,active=active,active_after=active_after,squared_error=squared_error))
with (root/'subsets.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]))
    w.writeheader()
    w.writerows(results)
for target in ['all']+sorted({g['target'] for g in groups}):
    print(target)
    for s in [8,4,2]:
        a=[r for r in results if r['size']==s and (target=='all' or r['target']==target)]
        def count(k):return sum(r[k] for r in a)
        def pct(k,n='subsets'):return round(100*count(k)/count(n),2)
        print(s,len(a),count('subsets'),count('rtg_signal'),pct('rtg_signal'),pct('mixed_end'),pct('active','turns'),pct('active_after','turns'),round(math.sqrt(count('squared_error')/count('turns')),3))
