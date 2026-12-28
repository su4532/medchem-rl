"""Read only the recorded PPO training scores and advantage metadata, without model calls."""
import json
from pathlib import Path
def load(p):return json.loads(Path(p).read_text())
base=Path("results")
resume=load(base/'resume.json')
assert resume['updates']==450 and resume['groups']==461
model=resume['checkpoint'].split('/')[2]
session=base/'sessions'/model.replace(':','-')
gs=[]
for n in range(412,462):
    g=session/f'group-{n:03d}'
    m=load(g/'metrics.json')
    assert m['updates']==n-11 and m['signal']
    c=load(g/'credit.json')
    assert c['gamma']==1 and c['assignment']=='reward_to_go' and c['normalization']=='none'
    lanes=load(g/'applied.json')
    assert len(lanes)==8
    results=[load(g/f'sample-{i:02d}/result.json') for i in range(8)]
    assert all(r['behavior_version']==model+'/update-'+str(n-12) for r in results)
    assert len({r['environment_id'] for r in results})==1
    assert [r['new_elites'] for r in results]==m['elite_counts']
    e=results[0]['elite_count']
    assert all(r['elite_count']==e and r['starting_elite_recall_percent']==0 for r in results)
    compact=[[[r[k] for k in ['assay_index','original','local_cost','applied']] for r in lane] for lane in lanes]
    gs.append(dict(update=m['updates'],target=m['target'],elite_count=e,elite_counts=m['elite_counts'],returns=c['assay_returns'],lanes=compact))
print(json.dumps(gs,separators=(',',':')))
