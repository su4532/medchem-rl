"""Legal random-policy controls; no model calls or access to hidden endpoint outcomes."""
from pathlib import Path
import json,copy,sys,random,statistics,collections

OUT=Path(__file__).resolve().parent
RUN=OUT.parent/'rl_tinker_fixed10pct_20261128'
sys.path.insert(0,str(RUN/'source'))
from common import load_panel
from environment import Episode,distances

config=json.loads((RUN/'configuration.json').read_text())
rows,data=load_panel();row=copy.deepcopy(rows[config['environment_id']])
row.update(total_budget=8,additional_budget=7);data=data[row['environment_id']]
ep=Episode(row,data);cache={n:distances(ep.adj,n) for n in ep.nodes}
values={n:x['measurement'].get('p_activity') for n,x in ep.nodes.items()}
target=OUT/'additional_random_controls.json'
result=json.loads(target.read_text()) if target.exists() else []
for mode in ['empirical_jump_distribution_random_branch_and_endpoint',
             'best_measured_branch_random_distance_and_endpoint',
             'uniform_jump_distribution_random_branch_and_endpoint']:
    if any(r['policy']==mode for r in result):continue
    hits=0;gains=[];jumps=collections.Counter()
    for i in range(5000):
        rng=random.Random(20261129+i);trial=Episode(row,data);trial.cache=cache
        while not trial.terminal:
            options=trial.options()
            if not mode.startswith('best'):
                available=sorted({k for b in options for k in b['available_exact_jumps']})
                weights={1:3108,2:2397,3:95} if mode.startswith('empirical') else {1:1,2:1,3:1}
                k=rng.choices(available,weights=[weights[k] for k in available])[0]
                b=rng.choice([b['compound_id'] for b in options if k in b['available_exact_jumps']])
            else:
                # Only measured pActivities enter this policy's branch choice.
                measured=lambda b:values[trial.to_node[b['compound_id']]] if values[trial.to_node[b['compound_id']]] is not None else -999
                best=max(measured(b) for b in options)
                option=rng.choice([b for b in options if measured(b)==best])
                b=option['compound_id'];k=rng.choice(option['available_exact_jumps'])
            jumps[k]+=1;n=rng.choice(trial.shell(trial.to_node[b],k))
            trial.step(dict(action='branch',branch_compound_id=b,exact_jumps=k,rationale='Random control.'))
            trial.step(dict(action='assay',compound_id=trial.to_id[n],rationale='Random control.'))
        hits+=trial.score()['success']
        gains.append(max(values[n] for n in trial.measured if values[n] is not None)-values[row['start_id']])
    result.append(dict(policy=mode,episodes=5000,elite_hits=hits,elite_rate=hits/5000,
                       mean_gain=statistics.mean(gains),jumps=dict(jumps)))
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result[-1]),flush=True)
