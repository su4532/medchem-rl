"""Read the saved native PPO diagnostics and align them with training responses."""
from pathlib import Path
import json
def read(p):return json.loads(p.read_bytes())
rows=[]
A=Path('rl_async32_450_20261227')
for name in ('stage1','stage2','main'):
 d=A/name
 for rel in read(d/'resume.json')['committed']:
  p=d/rel
  m=read(p/'metrics.json')
  q=read(p/'native-ppo.json')['audits']
  n=0
  for g in m['groups']:
   for j,lane in enumerate(read(p/f"group-{g['index']:02d}"/'applied.json')):
    for k,v in enumerate(lane):
     if v['applied']==0:continue
     x=q[n]; n+=1
     assert x['tokens']==v['generated']
     assert 0<=x['surrogate_clipped']<=x['outside']<=x['tokens']
     rows.append([g['updates'],g['target'],j,k,x['tokens'],x['surrogate_clipped'],x['outside'],x['kl'],g['lag'],int(v['cutoff'])])
  assert n==len(q)
print(json.dumps(rows))
