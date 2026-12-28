"""Verify the saved checkpoint 450 comparison against the original graph data."""
from pathlib import Path
from collections import Counter,defaultdict
import statistics as st, math, json, csv, hashlib, gzip
assert __debug__
root=Path(__file__).resolve().parent
out=root/'results'
panel=root.parent/'rl_multitarget20_ppo400_20261223'
read=lambda x:json.loads(x.read_bytes())
r=read(out/'report.json')
prev=read(root.parent/'rl_length_from365_20261225/results/report.json')
plan=read(panel/'panel-plan.json')
resume=read(out/'resume.json')
backup=read(out/'s3-backup-receipt.json')
assert backup['complete'] and backup['evaluation_summaries']==9
assert r['status']=='complete' and resume['updates']==backup['updates']==r['updates']==450
assert r['checkpoint']==resume['checkpoint']==backup['checkpoint']==resume['milestones']['450']
assert plan['assay_budget_percent']==20 and r['config']['max_new_tokens']==16384
for line in (out/'verified-files.sha256').read_text().splitlines():
    hexd,filename=line.split(None,1)
    assert hashlib.sha256((root/filename).read_bytes()).hexdigest()==hexd
targets=r['selection']['heldout_targets']
assert len(set(targets))==len(targets)==8 and targets==prev['selection']['heldout_targets']
v=r['evaluations']
keys=['base','update-300','update-400','update-450']
for k in keys[:-1]: assert prev['evaluations'][k]==v[k]
latest=out/'evaluation/update-450'
assert read(latest/'summary.json')==v[keys[-1]] and set(v[keys[-1]]['targets'])==set(targets)
assert len(list(latest.glob('*/sample-*/result.json')))==64
def scores(k,t):return v[k]['targets'][t]['episodes']
def export(name, rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
counts={}; summary=[];seedset=set()
for t in targets:
    folder=panel/'panel'/t
    gpath=folder/'graph.json.gz'
    assert hashlib.sha256(gpath.read_bytes()).hexdigest()==plan['cases'][t]['graph_sha256']
    g=json.loads(gzip.decompress(gpath.read_bytes()))
    start=read(folder/'canonical-row.json')['start_id']
    adj=defaultdict(set)
    for edge in g['edges']:
        a,b=edge['source'],edge['target']
        adj[a].add(b);adj[b].add(a)
    exact={n['id']:n['measurement']['p_activity'] for n in g['nodes'] if n['measurement'].get('relation','=')=='=' and n['measurement'].get('p_activity') is not None}
    elites={n for n,val in exact.items() if val>=max(exact.values())-math.log10(3)-1e-10}
    assert start not in elites
    counts[t]=len(elites)
    budget=len(g['nodes'])*20//100
    seed0=plan['seed_domains']['evaluation']+list(plan['cases']).index(t)*32
    assert read(latest/t/'summary.json')==v[keys[-1]]['targets'][t]
    row=dict(target=t,total_budget=budget,elite_count=len(elites))
    for k in keys:
        es=scores(k,t)
        assert len(es)==8 and [s['seed'] for s in es]==list(range(seed0,seed0+8))
        for i,e in enumerate(es):
            if k=='update-450':
                assert e==read(latest/t/f'sample-{i:02d}'/'result.json')
                seedset.add(e['seed'])
            assert e['environment_id']==g['environment_id'] and e['behavior_version']==v[k]['policy']
            m=e['measured_node_ids']
            assert e['total_budget']==budget and m[0]==start and len(m)==len(set(m))==e['measurements']==e['new_assays']+1<=budget
            assert (e['termination']=='budget_exhausted' and len(m)==budget) or (e['termination']=='output_limit' and len(m)<budget)
            seen={start}
            for a in m[1:]:
                assert adj[a]&seen
                seen.add(a)
            hits=len(elites&seen)
            assert e['elite_count']==len(elites) and e['elite_recovered']==e['new_elites']==hits
            assert math.isclose(100*hits/len(elites),e['elite_recall_percent'])
            assert len(e['immediate_rewards'])==len(m)-1
            assert all(math.isclose(z,int(node in elites)/len(elites)) for z,node in zip(e['immediate_rewards'],m[1:]))
        row[k+'_total_hits']=sum(e['elite_recovered'] for e in es)
        row[k+'_recall_pct']=st.mean(e['elite_recall_percent'] for e in es)
        row[k+'_cutoffs']=sum(e['termination']=='output_limit' for e in es)
    for k in ['base','update-400']:row['delta_vs_'+k+'_pp']=row['update-450_recall_pct']-row[k+'_recall_pct']
    summary.append(row)
assert len(seedset)==64
export('heldout-by-target.csv',summary)
table=[]
for k in keys:
    es=[e for t in targets for e in scores(k,t)]
    m=r['heldout_summary'][k]
    assert math.isclose(st.mean(e['elite_recall_percent'] for e in es),m['recall_pct'])
    assert sum(e['termination']=='output_limit' for e in es)==m['cutoffs']
    assert sum(e['turns']-e['new_assays'] for e in es)==m['invalid_including_cutoffs']
    assert sum(e['output_tokens'] for e in es)/sum(e['new_assays'] for e in es)==m['tokens_per_assay']
    assert st.mean(len({e['measured_node_ids'][1] for e in scores(k,t) if e['new_assays']}) for t in targets)==m['distinct_first']
    assert st.mean(len({tuple(e['measured_node_ids'][1:]) for e in scores(k,t)}) for t in targets)==m['distinct_paths']
    table.append(dict(checkpoint=k,**m,other_invalid=m['invalid_including_cutoffs']-m['cutoffs'],completed_new_assays=sum(e['new_assays'] for e in es)))
export('heldout-summary.csv',table)
# Integer arithmetic for the sign-flip distributions and the fixed-panel bootstrap.
den=math.lcm(*counts.values())
def dist(steps):
    c=Counter({0:1})
    for step in steps:
        h=Counter(step);n=Counter()
        for a,b in c.items():
            for x,y in h.items():n[a+x]+=b*y
        c=n
    return c
def stats(arr):
    c=dist([(z,-z) for z in arr if z])
    return dict(wins=sum(x>0 for x in arr),ties=arr.count(0),losses=sum(x<0 for x in arr),
          p=sum(w for x,w in c.items() if abs(x)>=abs(sum(arr)))/sum(c.values()))
comp={}
for k,ref in [('base',r['heldout_vs_base']['update-450']),('update-400',r['heldout_vs_400'])]:
    d=[[(b['elite_recovered']-a['elite_recovered'])*(den//counts[t]) for a,b in zip(scores(k,t),scores(keys[-1],t),strict=True)] for t in targets]
    totals=list(map(sum,d)); gain=100*sum(totals)/(64*den)
    assert math.isclose(gain,ref['macro_delta_pp']) and stats(totals)['p']==ref['target_unit_p']
    half=2.3646242516*100*st.stdev(totals)/(den*8*math.sqrt(8))
    b=dist([row for row in d for _ in range(8)])
    def q(p):
        n=0
        for val,freq in sorted(b.items()):
            n+=freq
            if n*1000>=p*8**64:return val*100/(den*64)
    comp[k]=dict(mean_gain_pp=gain,by_target_pp=ref['target_delta_pp'],target=stats(totals),target_t95_pp=[gain-half,gain+half],paired_seed=stats(sum(d,[])),fixed_panel_bootstrap95_pp=[q(25),q(975)])
report=dict(verified_rollouts=64,assay_budget_percent=20,comparisons_450_vs=comp,
    method='Equal weight across eight held-out targets and eight matched seeds each. Two-sided exact paired sign flips at each level. Target uncertainty uses an approximate t interval with 7 df. Fixed-panel percentile intervals resample pairs independently within each target. All exploratory and unadjusted.')
print(json.dumps(report,indent=2))
(out/'paired-comparisons.json').write_text(json.dumps(report,indent=2)+'\n')
