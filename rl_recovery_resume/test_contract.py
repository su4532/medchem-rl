import copy
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'source'))
from common import *

rows,data=load_panel()
for row in rows.values():
    ep=Episode(row,data[row['environment_id']])
    initial=shaped_score(ep)
    assert initial['pactivity_gain']==0 and initial['training_reward']==0
    values={k:v['measurement'].get('p_activity') for k,v in ep.nodes.items()}
    best=max((v,k) for k,v in values.items() if v is not None)[1]
    ep.measured.append(best)
    s=shaped_score(ep)
    assert s['binary_reward']==1 and s['training_reward']==values[best]-values[row['start_id']]+5
    extra=next(k for k in values if k not in ep.measured)
    ep.measured.append(extra)
    assert shaped_score(ep)['training_reward']==s['training_reward'],'Assay usage must never deduct reward'
    ep.measured=ep.measured[:1]
    censored=next((k for k,v in values.items() if v is None),None)
    if censored:
        ep.measured.append(censored)
        assert shaped_score(ep)['training_reward']==0
    obs=observation(ep,[],'shaped')
    assert 'bonus of 5' in obs['task'] and 'no assay-cost penalty or additional reward' not in obs['task']
    for bad in ('cost','loss','penalty','"action":"stop"'):
        assert bad not in obs['task'].lower()
    assert 'private' not in obs and 'elite_ids' not in obs
    for feedback in [[],[dict(error='invalid',remaining_corrections=2)]]:
        obs=observation(ep,feedback,'binary')
        assert obs['task']==INSTRUCTIONS
assert seed_for(1,0)==seed_for(1,0) and seed_for(1,0)!=seed_for(1,1)
print('PASS: exact-value shaped reward, zero starting gain, hidden labels, and frozen binary contract.')
