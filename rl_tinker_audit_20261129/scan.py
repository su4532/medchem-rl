import collections,copy,json,math,random,statistics,sys
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
RUN=OUT.parent/'rl_tinker_fixed10pct_20261128'
sys.path.insert(0,str(RUN/'source'))
from common import load_panel,read,save
from environment import Episode,distances

config=read(RUN/'configuration.json');rows,pools=load_panel();row=copy.deepcopy(rows[config['environment_id']]);data=pools[row['environment_id']]
row.update(total_budget=8,additional_budget=7)
ep=Episode(row,data);values={n:x['measurement'].get('p_activity') for n,x in ep.nodes.items()}
best=max(v for v in values.values() if v is not None);threshold=best-math.log10(3)
elite={n for n,v in values.items() if v is not None and v>=threshold-1e-10};elite_ids={ep.to_id[n] for n in elite}
all_dist={n:distances(ep.adj,n) for n in ep.nodes}
save(OUT/'pool.json',dict(start=ep.measured[0],start_pactivity=values[ep.measured[0]],best_pactivity=best,
    threshold=threshold,elite=[dict(id=n,numeric_id=ep.to_id[n],pactivity=values[n],graph_distance=all_dist[ep.measured[0]][n],min_assays=math.ceil(all_dist[ep.measured[0]][n]/3)) for n in sorted(elite)]))

episode_rows=[];group_rows=[];success_trace=[]
for path in sorted((RUN/'results').rglob('result.json')):
    result=read(path);is_train='train' in path.parts
    phase='training' if is_train else path.parent.parent.name
    records=[read(p) for p in sorted(path.parent.glob('turn-*.json'))]
    best_seen=values[row['start_id']];last_improving_turn=-1;assay=0;best_first_assay=0
    available_events=exposure=choices=reasoning_tokens=completion_tokens=0;jumps=[];picked=[];turn_output_lengths=[]
    measured={row['start_id']};eligible_episodes=0;reachable_event_count=0
    for i,rec in enumerate(records):
        obs=rec['observation'];a=rec.get('action');ids=rec['output_ids'];completion_tokens+=len(ids);turn_output_lengths.append(len(ids))
        # Count reasoning-content tokens as a descriptive text-token proxy, not a loss mask.
        if a and a['action']=='branch':
            jumps.append(a['exact_jumps'])
            legal_union={n for b in measured for n,d in all_dist[b].items() if 1<=d<=3 and n not in measured}
            reachable_event_count+=bool(legal_union & elite)
        if obs['stage']=='selection':
            menu={x['compound_id'] for x in obs['available_choices']};choices+=len(menu)
            if menu & elite_ids:exposure+=1
            available_events+=1
        if a and a['action']=='assay':
            assay+=1;n=ep.to_node[a['compound_id']];measured.add(n);picked.append(a['compound_id'])
            if values[n] is not None and values[n]>best_seen:
                best_seen=values[n];last_improving_turn=i;best_first_assay=assay
        if result['success']:
            success_trace.append(dict(turn=i,stage=obs['stage'],action=a,output_tokens=len(ids),
                elite_choices=[x['compound_id'] for x in obs.get('available_choices',[]) if x['compound_id'] in elite_ids],
                measured_pactivities=[x['measurement'].get('p_activity') for x in obs['assay_history']]))
    assert result['success']==bool(set(result['measured_node_ids']) & elite)
    gain=best_seen-values[row['start_id']]
    assert abs(gain-result['pactivity_gain'])<1e-10 and abs(result['training_reward']-(gain+5*result['success']))<1e-10
    episode_rows.append(dict(path=str(path.relative_to(RUN)),phase=phase,success=result['success'],gain=gain,reward=result['training_reward'],
        first_hit_new_assay=result['first_hit_measurement']-1 if result['success'] else None,
        measured_node_ids=result['measured_node_ids'],selected_ids=picked,turns=len(records),completion_tokens=completion_tokens,
        elite_exposure_events=exposure,elite_reachable_branch_events=reachable_event_count,
        selection_events=available_events,mean_menu_size=choices/max(1,available_events),jumps=jumps,
        tokens_after_last_potency_improvement=sum(turn_output_lengths[last_improving_turn+1:]),
        last_potency_improvement_assay=best_first_assay,termination=result['termination']))
progress=read(RUN/'progress.json')
for name in progress['group_records']:
    m=read(RUN/name);folder=RUN/'results/train'/f"group-{m['group']:03d}"
    results=[read(p) for p in sorted(folder.glob('sample-*/result.json'))]
    rewards=[x['training_reward'] for x in results]
    assert rewards==m['rewards'];advs=[r-statistics.mean(rewards) for r in rewards];assert advs==m['advantages']
    sizes=[x['output_tokens'] for x in results]
    group_rows.append(dict(group=m['group'],updates=m['updates'],mean_reward=m['mean_reward'],elite_hits=m['elite_hits'],
        reward_std=statistics.pstdev(rewards),adv_min=min(advs),adv_max=max(advs),unique_advantages=len(set(advs)),
        tokens=sum(sizes),gradient=m['optimizer_metrics']['unclipped_grad_l2:mean'],
        likelihood_error=m['training_metrics']['max_likelihood_error'],
        absolute_advantage_token_mass=sum(abs(a)*n for a,n in zip(advs,sizes)),
        signed_advantage_token_mass=sum(a*n for a,n in zip(advs,sizes)),
        loss_from_counts=-sum(a*n for a,n in zip(advs,sizes))/config['loss_divisor'],reported_loss=m['training_metrics']['pilot_loss']))

def summarize(episodes):
    jumps=collections.Counter(k for e in episodes for k in e['jumps']);selected=collections.Counter(x for e in episodes for x in e['selected_ids'])
    outputs=sum(e['completion_tokens'] for e in episodes)
    return dict(episodes=len(episodes),elite_hits=sum(e['success'] for e in episodes),mean_gain=statistics.mean(e['gain'] for e in episodes),
        episodes_exposed_to_elite=sum(e['elite_exposure_events']>0 for e in episodes),elite_exposure_events=sum(e['elite_exposure_events'] for e in episodes),
        elite_reachable_branch_events=sum(e['elite_reachable_branch_events'] for e in episodes),selection_events=sum(e['selection_events'] for e in episodes),
        jumps=dict(jumps),selected_most_common=selected.most_common(12),mean_output_tokens=statistics.mean(e['completion_tokens'] for e in episodes),
        completion_tokens=outputs,tokens_after_last_potency_improvement=sum(e['tokens_after_last_potency_improvement'] for e in episodes),
        fraction_tokens_after_last_potency_improvement=sum(e['tokens_after_last_potency_improvement'] for e in episodes)/outputs,
        termination_counts=dict(collections.Counter(e['termination'] for e in episodes)))

summaries={phase:summarize([e for e in episode_rows if e['phase']==phase]) for phase in sorted({e['phase'] for e in episode_rows})}
train=[e for e in episode_rows if e['phase']=='training']
for lo,hi in [(0,20),(20,40),(40,60),(60,80),(80,100)]:
    selected=[e for e in train if lo<=int(e['path'].split('/')[2].split('-')[1])<hi]
    summaries[f'train_groups_{lo}_{hi-1}']=summarize(selected)
save(OUT/'episode_diagnostics.json',episode_rows);save(OUT/'group_diagnostics.json',group_rows);save(OUT/'successful_trace_actions.json',success_trace)
save(OUT/'behavior_summary.json',summaries)
print(json.dumps(summaries,indent=2),flush=True)

random_rows=[]
for mode in ['uniform_branch_then_endpoint','uniform_legal_endpoint']:
    n=5000;hits=0;gains=[];exposed=0
    for seed in range(n):
        rng=random.Random(20261129+seed);trial=Episode(row,data);trial.cache=all_dist
        while not trial.terminal:
            options=[(b['compound_id'],k) for b in trial.options() for k in b['available_exact_jumps']]
            if mode=='uniform_branch_then_endpoint':b,k=rng.choice(options);node=rng.choice(trial.shell(trial.to_node[b],k))
            else:
                mapping={}
                for b,k in options:
                    for node in trial.shell(trial.to_node[b],k):mapping.setdefault(node,[]).append((b,k))
                node=rng.choice(sorted(mapping));b,k=rng.choice(mapping[node])
            trial.step(dict(action='branch',branch_compound_id=b,exact_jumps=k,rationale='Random legal branch.'))
            trial.step(dict(action='assay',compound_id=trial.to_id[node],rationale='Random legal endpoint.'))
        score=trial.score();hits+=score['success'];gains.append(max(values[x] for x in trial.measured if values[x] is not None)-values[row['start_id']])
    random_rows.append(dict(policy=mode,episodes=n,elite_hits=hits,elite_rate=hits/n,mean_gain=statistics.mean(gains)))
save(OUT/'random_controls.json',random_rows);print('RANDOM',json.dumps(random_rows),flush=True)
