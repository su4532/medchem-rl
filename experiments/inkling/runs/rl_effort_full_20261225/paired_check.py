"""Recompute every paired endpoint and add a descriptive equal-assay sensitivity check."""
from pathlib import Path
from itertools import product
import json,math,statistics
root=Path(__file__).resolve().parent
r=json.loads((root/'results/report.json').read_text())
p=r['panels']
base=p['base_adjusted']['targets']
ppo=p['ppo_reference']['targets']
rows=[]
for name in base:
    for a,b in zip(base[name]['episodes'],ppo[name]['episodes'],strict=True):
        assert a['seed']==b['seed'] and a['elites']==b['elites']
        cap=min(a['generated'],b['generated'])
        match=[ [k for n,k in arm['completions'] if n<=cap] for arm in (a,b) ]
        n=min(map(len,match))
        def pct(hist):return 100*sum(hist)/a['elites']
        rows.append(dict(target=name,seed=a['seed'],output_cap=cap,used=n,
            original=[a['recall'],b['recall']],equal_output=[pct(x) for x in match],
            equal_assays=[pct(x[:n]) for x in match]))
assert len(rows)==64
def stats(field):
    u,v=[statistics.mean(x[field][i] for x in rows) for i in (0,1)]
    diff={k:statistics.mean(x[field][1]-x[field][0] for x in rows if x['target']==k) for k in base}
    obs=abs(sum(diff.values()))
    p=sum(abs(sum(a*b for a,b in zip(diff.values(),s)))>=obs-1e-9 for s in product([-1,1],repeat=8))/256
    return dict(vanilla=u,ppo=v,delta_pp=v-u,p=p,deltas=diff)
results={f:stats(f) for f in ('original','equal_output','equal_assays')}
for name,prior in [('original',r['ppo_minus_base_pp']['high']),('equal_output',r['equal_spend_sensitivity']['high']['ppo_minus_base_pp'])]:
    assert results[name]['p']==prior['target_unit_p']
    assert math.isclose(results[name]['delta_pp'],prior['macro_delta_pp'])
for a in rows:
    assert a['used']<=max(r['panels']['base_adjusted']['targets'][a['target']]['episodes'][0]['budget']-1,0)
o=dict(results=results,mean_assays=statistics.mean(x['used'] for x in rows),episodes=rows)
(root/'results/paired_check.json').write_text(json.dumps(o,indent=2))
print(o['mean_assays'],results['equal_assays'])
