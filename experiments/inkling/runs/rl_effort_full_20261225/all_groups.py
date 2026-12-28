"""Aggregate full training history through the checkpoint paused for evaluation."""
import json
from pathlib import Path
from statistics import mean
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
r=read(D/'paused.json')
root=D.parent/'rl_multitarget20_ppo400_20261223'/'results'
session=root/'sessions'/r['checkpoint'].split('/')[2].replace(':','-')
schedule=read(root/'selection.json')['training_targets']
rows=[]
for i in range(1,r['groups']+1):
    g=session/f'group-{i:03d}'
    m=read(g/'metrics.json')
    assert m['target']==schedule[(i-1)%8] and m['group']==i and m['updates']==int(m['signal'])+(rows[-1]['update'] if rows else 0)
    s=[read(g/f'sample-{j:02d}'/'result.json') for j in range(8)]
    total=sum(a['output_tokens'] for a in s)
    turns=sum(a['turns'] for a in s)
    assert abs(total/turns-m['mean_tokens_per_completion'])<1e-6
    rows.append(dict(group=i,update=m['updates'],target=m['target'],tokens=total,turns=turns,
           cutoffs=sum(a['termination']=='output_limit' for a in s),
           complete=sum(a['termination']=='budget_exhausted' for a in s),
           recall=mean(a['elite_recall_percent'] for a in s)))
assert rows[-1]['update']==350
(D/'all_groups.json').write_text(json.dumps(rows,indent=2))
print('Windows',len(rows)-23,'total',len(rows)*8,'first cutoff',next(x['group'] for x in rows if x['cutoffs']))
