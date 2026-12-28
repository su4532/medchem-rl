"""Descriptive prefix analysis of the verified full-context report. No sampling."""
from pathlib import Path
from itertools import product
from statistics import mean, stdev
import json, csv, hashlib, math
D=Path(__file__).resolve().parent
S=D.parent/'rl_effort_full_20261225'
def read(p):return json.loads(p.read_text())
verified=read(S/'results/VERIFIED')
for rel,key in [('results/report.json','report'),('evaluation-plan.json','plan')]:
    assert hashlib.sha256((S/rel).read_bytes()).hexdigest()==verified[key+'_sha256']
report=read(S/'results/report.json')
plan=read(S/'plan.json')
assert hashlib.sha256((S/'plan.json').read_bytes()).hexdigest()==read(S/'evaluation-plan.json')['plan_sha256']
labels=plan['heldout']
assert verified['replayed']==128 and len(labels)==8
arms=['base_adjusted','ppo_reference']
panel=report['panels']
rows={}
for t in labels:
    for a in arms:
        rows[a,t]=panel[a]['targets'][t]['episodes']
        assert [e['seed'] for e in rows[a,t]]==plan['seeds'][t] and len(rows[a,t])==8
        for e in rows[a,t]:
            cs=e['completions']
            assert sum(h for n,h in cs)==e['recovered'] and len(cs)==e['assays']
            assert cs[-1][0]<=e['generated']
            assert all(0<n<=e['generated'] and h in (0,1) for n,h in cs)
            assert all(i[0]<j[0] for i,j in zip(cs,cs[1:]))
            assert math.isclose(100*e['recovered']/e['elites'],e['recall'])
    assert len({(e['elites'],e['budget']) for a in arms for e in rows[a,t]})==1
all_ep=[e for p in rows.values() for e in p]
max_common_k=min(e['assays'] for e in all_ep)
assert max_common_k==19 and min(e['generated'] for e in all_ep)>32768
def score(e,kind,val):
    if kind=='assays':
        seq=e['completions'][:val]
        assert val==len(seq)
        n=seq[-1][0]
    else:
        n=e['generated'] if kind=='full' else min(val,e['generated'])
        seq=[pair for pair in e['completions'] if pair[0]<=n]
    hits=sum(h for _,h in seq)
    return [100*hits/e['elites'],len(seq),n,hits]
per_target=[]
def compare(kind,val,detail=False):
    bytarget=[]
    for t in labels:
        r=dict(type=kind,limit=val,target=t,pairs=8,elites=rows[arms[0],t][0]['elites'],
               new_assay_allowance=rows[arms[0],t][0]['budget']-1)
        for name,a in zip(('base','ppo'),arms):
            scores=[score(e,kind,val) for e in rows[a,t]]
            for field,col in zip(('recall_pct','new_assays','output_tokens','distinct_elites'),zip(*scores)):
                r[name+'_'+field]=mean(col)
        r['delta_pp']=r['ppo_recall_pct']-r['base_recall_pct']
        bytarget.append(r)
    if detail:per_target.extend(bytarget)
    summary=dict(type=kind,limit=val)
    for key in bytarget[0]:
        if key.startswith(('ppo_','base_')) or key=='delta_pp':
            summary[key]=mean(r[key] for r in bytarget)
    if detail:
        diff=[r['delta_pp'] for r in bytarget]
        score0=abs(sum(diff))
        summary['p_two_sided_flip']=sum(abs(sum(x*y for x,y in zip(diff,s)))>=score0-1e-9
                                      for s in product((-1,1),repeat=len(diff)))/2**len(diff)
        halfwidth=2.3646242515927844*stdev(diff)/math.sqrt(len(diff))
        summary['approx_t95_low']=mean(diff)-halfwidth
        summary['approx_t95_high']=mean(diff)+halfwidth
        summary['win_tie_loss']='/'.join(str(sum(f(x) for x in diff)) for f in (lambda v:v>0,lambda v:v==0,lambda v:v<0))
    return summary
def save(n,rs):
    with (D/n).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)
limits=[16384,32768,65536,98304,131072,137171,163840,196608,262144]
summ=[compare('tokens',cap,True) for cap in limits]+[compare('full',None,True)]
summ.extend(compare('assays',k,True) for k in range(1,max_common_k+1))
for row in summ:
    if row['limit']==137171:
        ctrl=report['common_token_allowance']['high']
        for name in ['base','ppo']:
            for our,their in [('recall_pct','recall'),('new_assays','assays'),('output_tokens','tokens')]:
                assert math.isclose(row[name+'_'+our],ctrl[name][their])
        assert math.isclose(row['p_two_sided_flip'],ctrl['ppo_minus_base_pp']['target_unit_p'])
    if row['limit'] in (19,32768,137171,None):print(row)
save('summary.csv',summ)
save('per-target.csv',per_target)
