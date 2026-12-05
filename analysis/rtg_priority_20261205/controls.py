"""CPU-only public-observation baselines and evaluator-only budget bounds.

No model/service access. New holdout excluded. Bounds are explicitly not exact
optimal values; the feasible greedy oracle is a lower bound on the optimum.
"""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import random
import statistics
import sys

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
SOURCE=REPO/'rl_rtg_sweep_20261204/source';sys.path.insert(0,str(SOURCE))
from environment import Episode,distances,save,digest
from train import aggregate,configured_rows,load_panel,read

POLICIES=['random','best_measured','best_measured_local']


def action(obs,rng,policy):
    """Entire policy input is the same public observation available to the LLM."""
    if policy not in POLICIES:raise ValueError('Unknown policy')
    if obs['stage']=='selection':
        return dict(action='assay',compound_id=rng.choice(obs['available_choices'])['compound_id'],rationale='Choose a legal unmeasured candidate.')
    choices=[(o['compound_id'],k) for o in obs['branch_options'] for k in o['available_exact_jumps']]
    if policy!='random':
        values={r['compound_id']:r['measurement']['p_activity'] for r in obs['assay_history']
                if r['measurement'].get('relation','=')=='=' and r['measurement'].get('p_activity') is not None}
        best=max(values.get(n,-math.inf) for n,k in choices)
        choices=[(n,k) for n,k in choices if values.get(n,-math.inf)==best]
        if policy=='best_measured_local':
            shortest=min(k for n,k in choices);choices=[(n,k) for n,k in choices if k==shortest]
    n,k=rng.choice(choices)
    return dict(action='branch',branch_compound_id=n,exact_jumps=k,rationale='Choose a legal measured branch.')


def episode(row,data,seed,policy,shared_cache=None):
    ep=Episode(row,data);rng=random.Random(seed)
    if shared_cache is not None:ep.cache=shared_cache
    while not ep.terminal:ep.step(action(ep.observation(),rng,policy))
    return dict(environment_id=row['environment_id'],seed=seed,policy=policy,**ep.score())


def elite_nodes(ep):
    exact={n:x['measurement']['p_activity'] for n,x in ep.nodes.items() if x['measurement'].get('relation','=')=='=' and x['measurement'].get('p_activity') is not None}
    cutoff=max(exact.values())-math.log10(3)-1e-10
    return {n for n,v in exact.items() if v>=cutoff}


def bounds(row,data):
    ep=Episode(row,data);elites=elite_nodes(ep);d=distances(ep.adj,row['start_id']);k=row['total_budget']-1
    reachable={n for n in elites if n in d and math.ceil(d[n]/3)<=k}
    initial=int(row['start_id'] in elites)
    upper=100*(initial+min(k,len(reachable-{row['start_id']})))/len(elites)
    # With full labels, greedily route toward the nearest unmeasured elite.
    # Every chosen endpoint passes the same Episode.step legality/budget checks.
    while not ep.terminal:
        measured=set(ep.measured);parents={n:None for n in ep.measured};q=deque(ep.measured);target=None
        while q:
            u=q.popleft()
            if u in elites and u not in measured:target=u;break
            for v in sorted(ep.adj[u]):
                if v not in parents:parents[v]=u;q.append(v)
        if target is None:break
        path=[target]
        while parents[path[-1]] is not None:path.append(parents[path[-1]])
        path.reverse();steps=min(3,len(path)-1);endpoint=path[steps]
        ep.step(dict(action='branch',branch_compound_id=ep.to_id[path[0]],exact_jumps=steps,rationale='Evaluator-only clairvoyant path.'))
        ep.step(dict(action='assay',compound_id=ep.to_id[endpoint],rationale='Evaluator-only endpoint measurement.'))
    score=ep.score()
    if score['elite_recall_percent']>upper+1e-8:raise AssertionError('Invalid upper bound')
    return dict(environment_id=row['environment_id'],elite_count=len(elites),total_budget=row['total_budget'],
        reachable_elites=len(reachable),feasible_oracle_recall_percent=score['elite_recall_percent'],
        recall_upper_bound_percent=upper,feasible_oracle_measured=score['measured_node_ids'],
        definition='Upper bound: individually reachable elites and remaining assay slots; not jointly route-tight. Feasible oracle: greedy nearest-elite routing with hidden labels, legal 1/2/3 jumps; lower bound on optimal recall, not a policy baseline.')


def main(output,repeats=32):
    output.mkdir(parents=True,exist_ok=True);panel=REPO/'rl_rtg_sweep_20261204/panel'
    rows,pools,splits=load_panel(panel);base=read(REPO/'rl_rtg_sweep_20261204/configs/10pct_low_lr.json')
    config=dict(repeats=repeats,seed=20261205,allowances=[5,10],policies=POLICIES,split='validation',
        manifest_sha256=digest(panel/'manifest.json'),splits_sha256=digest(panel/'splits.json'),source_sha256=digest(Path(__file__)))
    if (output/'experiment.json').exists() and read(output/'experiment.json')!=config:raise ValueError('Offline control drift')
    save(output/'experiment.json',config);report={}
    for allowance in config['allowances']:
        active=configured_rows(rows,pools,dict(base,assay_budget_percent=allowance));part={}
        shared_caches={eid:{} for eid in splits['validation']}
        for policy in POLICIES:
            results=[]
            for eid in splits['validation']:
                path=output/f'{allowance}pct'/policy/f'{eid}.json'
                if path.exists():records=read(path)
                else:
                    records=[episode(active[eid],pools[eid],config['seed']+i,policy,shared_caches[eid]) for i in range(repeats)]
                    save(path,records)
                results.extend(records)
                save(output/'monitor.json',dict(status='running',allowance=allowance,policy=policy,last_campaign=eid,completed_episodes=len(results)))
            part[policy]=aggregate(results)
        oracle=[bounds(active[eid],pools[eid]) for eid in splits['validation']]
        part['oracle_bounds']=dict(per_environment=oracle,
            mean_feasible_oracle_recall_percent=statistics.mean(r['feasible_oracle_recall_percent'] for r in oracle),
            mean_recall_upper_bound_percent=statistics.mean(r['recall_upper_bound_percent'] for r in oracle))
        report[str(allowance)]=part
        save(output/'comparison.json',report)
    save(output/'monitor.json',dict(status='complete',scope='Validation only; no model calls or holdout evaluation',episodes_per_policy_per_allowance=10*repeats))
    plot(output,report)


def plot(output,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,5))
    for ax,allowance in zip(axes,[5,10]):
        d=report[str(allowance)];names=['Random','Best measured','Best measured\nlocal'];values=[d[p]['mean_elite_recall_percent'] for p in POLICIES]
        bars=ax.bar(names,values,color=['#999999','#557b9d','#398276']);ax.bar_label(bars,fmt='%.1f%%',padding=3)
        upper=d['oracle_bounds']['mean_recall_upper_bound_percent'];feasible=d['oracle_bounds']['mean_feasible_oracle_recall_percent']
        ax.axhline(upper,c='#9e4848',ls='--',label=f'Recall upper bound: {upper:.1f}%')
        ax.axhline(feasible,c='#c78d3f',ls=':',label=f'Feasible clairvoyant route: {feasible:.1f}%')
        ax.set(title=f'{allowance}% assay allowance',ylabel='Mean elite recall (%)',ylim=(0,max(upper,feasible,*values)*1.18));ax.legend(fontsize=8)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Cheap legal-policy controls and budget bounds · 10 validation campaigns\n32 random rollout seeds per baseline; bounds use hidden labels for evaluation only',fontsize=11)
    fig.tight_layout();fig.savefig(output/'controls.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--repeats',type=int,default=32);a=p.parse_args();main(a.output,a.repeats)
