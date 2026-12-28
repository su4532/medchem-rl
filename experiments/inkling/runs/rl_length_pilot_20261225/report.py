"""Fixed target-weighted evaluation. No inference, model calls or changes to trajectories."""
from collections import Counter
import itertools, json, math
from statistics import mean
from pathlib import Path
from tail_cost import measure

def summarize_eval(scores,records):
    attempts=[]; paths=[]; lanes=[]
    for s,lane in zip(scores,records,strict=True):
        turns=[measure(r) for r in lane]
        attempts.extend(turns)
        paths.append(tuple(s['measured_node_ids'][1:]))
        lanes.append(dict(seed=s['seed'],recall=s['elite_recall_percent'],elites=s['elite_recovered'],
            new_assays=s['new_assays'],termination=s['termination'],tokens=s['output_tokens'],
            reasoning=sum(t['reasoning'] for t in turns),invalid=sum(t['invalid'] for t in turns)))
    n=sum(s['new_assays'] for s in scores)
    lengths=sorted(t['reasoning'] for t in attempts)
    assert len({s['total_budget'] for s in scores})==len({s['elite_count'] for s in scores})==1
    return dict(recall=mean(s['elite_recall_percent'] for s in scores),budget=scores[0]['total_budget'],
        elite_pool=scores[0]['elite_count'],recovered=[s['elite_recovered'] for s in scores],
        episodes=lanes,n=len(scores),cutoffs=sum(t['cutoff'] for t in attempts),
        completed=sum(s['termination']=='budget_exhausted' for s in scores),
        terminations=dict(Counter(s['termination'] for s in scores)),new_assays=n,
        invalid=sum(t['invalid'] for t in attempts),turns=len(attempts),
        no_reasoning=sum(t['reasoning']==0 for t in attempts),
        total_tokens=sum(s['output_tokens'] for s in scores),visible_tokens=sum(t['visible'] for t in attempts),
        thinking_tokens=sum(lengths),p50=lengths[math.ceil(.50*len(lengths))-1],p95=lengths[math.ceil(.95*len(lengths))-1],
        distinct_first=len({p[0] for p in paths if p}),distinct_paths=len(set(paths)),
        distinct_measured=len({n for p in paths for n in p}))

def compare(out):
    read=lambda path:json.loads(path.read_text())
    plan=read(out.parent/'plan.json')
    targets=plan['heldout']
    scores={}; totals={}; training={}
    for name in ('start','control','penalty'):
        d=read(out/name/'eval'/'summary.json')
        arm=read(out/name/'finished.json')
        assert arm['checkpoint']==d['checkpoint']
        if name=='start':
            assert arm['checkpoint']==plan['origin']
        else:
            history=read(out/name/'resume.json')['history']
            assert len(history)==len(plan['schedule'])
            for row,item in zip(history,plan['schedule'],strict=True):
                assert all(row[k]==item[k] for k in ['group','target','seeds'])
                assert row['positive_reversed']==0
                assert name=='penalty' or row['charged']==0
            training[name]=dict(arm,**{k:sum(row[k] for row in history) for k in
                 ('charged','new_negative','cutoffs','cost_only','total_tokens','sampling_seconds','updating_seconds')})
        t=d['targets']
        assert list(t)==targets
        for key,x in t.items():
            assert x['seeds']==plan['eval_seeds'][key]==[e['seed'] for e in x['episodes']]
            assert x['checkpoint']==d['checkpoint']
            assert x['n']==8 and math.isclose(x['recall'],100*mean(x['recovered'])/x['elite_pool'])
        agg={k:sum(x[k] for x in t.values()) for k in ['n','cutoffs','completed','invalid','turns',
             'total_tokens','new_assays','thinking_tokens','visible_tokens','no_reasoning']}
        agg.update(recall=mean(x['recall'] for x in t.values()),
             mean_distinct_first=mean(x['distinct_first'] for x in t.values()),
             mean_distinct_paths=mean(x['distinct_paths'] for x in t.values()),
             tokens_per_assay=agg['total_tokens']/agg['new_assays'] if agg['new_assays'] else None)
        scores[name]=t
        totals[name]=agg
    a,b=totals['control'],totals['penalty']
    diff={t:scores['penalty'][t]['recall']-scores['control'][t]['recall'] for t in targets}
    p=mean(int(abs(sum(d*sg for d,sg in zip(diff.values(),sgns)))>=abs(sum(diff.values()))-1e-9)
           for sgns in itertools.product([-1,1],repeat=len(targets)))
    criteria=dict(half_cutoffs=a['cutoffs']>0 and 2*b['cutoffs']<=a['cutoffs'],
        recall_within_two_points=mean(diff.values())>=-2,invalid_no_higher=b['invalid']<=a['invalid'],
        cheaper_per_assay=bool(a['new_assays'] and b['new_assays'] and b['tokens_per_assay']<a['tokens_per_assay']),
        diversity_no_lower=b['mean_distinct_first']>=a['mean_distinct_first'] and
            b['mean_distinct_paths']>=a['mean_distinct_paths'])
    return dict(decision='meets pilot criteria' if all(criteria.values()) else 'review before scaling',
        training=training,totals=totals,criteria=criteria,delta_by_target_pp=diff,
        delta_pp=mean(diff.values()),exploratory_target_signflip_p=p,by_target=scores,
        scope='Original panel at 20 percent, supplied start counted. Fresh seeds, eight target units. Pilot, one training seed.')
