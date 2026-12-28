import json,sys
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
r=read(D/'paused.json')
root=D.parent/'rl_multitarget20_ppo400_20261223'/'results'
session=root/'sessions'/r['checkpoint'].split('/')[2].replace(':','-')
rows=[]
for m in read(D/'all_groups.json'):
    i=m['group']
    if not m['cutoffs']:continue
    g=session/f'group-{i:03d}'
    c=read(g/'credit.json')
    assert c['assignment']=='reward_to_go' and c['gamma']==1 and c['normalization']=='none'
    for j,lane in enumerate(c['turns']):
        s=read(g/f'sample-{j:02d}'/'result.json')
        if s['termination']!='output_limit':continue
        rec=lane[-1]
        assert rec['turn']==s['turns']-1 and rec['return_to_go']==0 and rec['advantage']<=0
        assert rec['advantage']==-rec['leave_one_out_baseline']
        rows.append(dict(group=i,update=m['update'],target=m['target'],advantage=rec['advantage'],
            lost=s['total_budget']-s['measurements'],elite_recovered=s['elite_recovered']))
assert len(rows)==sum(m['cutoffs'] for m in read(D/'all_groups.json'))
(D/'cutoff_credit.json').write_text(json.dumps(rows,indent=2))
print(len(rows),Counter(r['advantage']<0 for r in rows),sum(r['lost'] for r in rows)/len(rows))
