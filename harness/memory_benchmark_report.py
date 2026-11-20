"""Paired, target-clustered comparison and offline raw-output replay audit."""
import argparse,collections,csv,json
from pathlib import Path
import numpy as np
from benchmark import save,digest
import memory_benchmark as b

METRICS=['net_reward','gain','queries_used','stopped','model_failed','pool_optimum_found','input_tokens','output_tokens','recorded_response_seconds']

def read_episode(rep,row,arm,condition):
    p=b.ROOT/f'replicate-{rep}'/'runs'/(arm+'--'+condition)/row['environment_id']/'evaluation.private.json'
    if not p.exists():return None
    d=json.loads(p.read_text());m=d['metrics']
    responses=[json.loads(x.read_text()) for x in p.parent.glob('step-*.response.json')]
    usage={k:sum(x['response'].get('usage',{}).get(k,0) for x in responses) for k in ['input_tokens','output_tokens']}
    elapsed=sum(x['transport'].get('elapsed_seconds') or 0 for x in responses)
    return dict(environment=row['environment_id'],target_group=row['target_overlay'].get('probe_target_id') or row['environment_id'],
        replicate=rep,arm=arm,condition=condition,status=d['status'],net_reward=m['net_reward'],gain=m['improvement'],
        queries_used=m['query_count'],stopped=int(m['stopped_by_model']),model_failed=int(d['status']=='model_failure'),
        pool_optimum_found=int(abs(m['full_pool_simple_regret'])<1e-9),evaluation_sha256=digest(p),**usage,
        recorded_response_seconds=elapsed,completed_responses=len(responses),
        responses_missing_elapsed=sum(x['transport'].get('elapsed_seconds') is None for x in responses))

def clustered_ci(values,groups):
    group_order=sorted(set(groups));sums=np.array([sum(v for v,g in zip(values,groups) if g==k) for k in group_order]);counts=np.array([groups.count(k) for k in group_order])
    rng=np.random.default_rng(20261112);ix=rng.integers(len(group_order),size=(10000,len(group_order)))
    samples=sums[ix].sum(1)/counts[ix].sum(1)
    return dict(mean=float(np.mean(values)),ci95=np.quantile(samples,[.025,.975]).tolist(),
        ci_simultaneous_three_models=np.quantile(samples,[.05/6,1-.05/6]).tolist(),target_groups=len(group_order),environments=len(values))

def audit():
    b.check();counts=collections.Counter();original=b.ext.call
    def replay(root,request,prefix):
        rec=json.loads(Path(str(prefix)+'.response.json').read_text());t=rec['transport']
        assert t['tool_events']==0
        if request['model']==b.ext.QWEN:
            from frontier_qwen_stream import audit as audit_stream
            audit_stream(root,prefix,request,rec)
        else:
            stem=str(prefix)+f".attempt-{t['attempt']}"
            events=[json.loads(line) for line in Path(stem+'.events.jsonl').read_text().splitlines()]
            receipt=json.loads(Path(stem+'.receipt.json').read_text())
            answer,usage=b.codex.parse_completed_events(events,receipt['returncode'])
            assert answer==rec['response']['output'][0]['content'][0]['text']
            assert usage==rec['response']['usage']
        counts['responses']+=1;counts['tool_events']+=t['tool_events'];return rec
    b.ext.call=replay
    try:
        for rep,row,arm,model,effort in b.jobs():
            result=b.ext.episode_result(b.ROOT/f'replicate-{rep}',row,arm,model,effort)
            assert result['status'] in ['complete','model_failure'];counts['episodes']+=1
    finally:b.ext.call=original
    save(b.ROOT/'final-audit.json',dict(status='PASS',network_calls=0,**counts,
        scope='Raw model outputs, tool absence, request reconstruction, deterministic transactions, final reward and frozen input hashes.'))

def report(final=False):
    if final:audit()
    manifest=json.loads((b.ROOT/'manifest.private.json').read_text())['environments'];eligible={k for k,r in manifest.items() if r.get('memory_reference')}
    episodes=[]
    for rep,row,arm,model,effort in b.jobs():
        model_arm,condition=arm.split('--');e=read_episode(rep,row,model_arm,condition)
        if e:episodes.append(e)
    if final:assert len(episodes)==len(b.jobs())
    if not episodes:raise ValueError('No completed episodes')
    with (b.ROOT/'per_episode.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(episodes[0]));w.writeheader();w.writerows(episodes)
    idx=collections.defaultdict(list)
    for e in episodes:idx[(e['arm'],e['condition'],e['environment'])].append(e)
    pairs=[];summary=[]
    historical=list(csv.DictReader((b.BASE/'per_episode.csv').open()))
    for arm,model,effort in b.ARMS:
        paired=[]
        for env in sorted(eligible):
            control=idx[(arm,'control',env)];ligand=idx[(arm,'ligand',env)]
            if len(control)!=3 or len(ligand)!=3:continue
            p=dict(arm=arm,environment=env,target_group=control[0]['target_group'])
            for metric in METRICS:
                p[metric+'_control']=float(np.mean([e[metric] for e in control]));p[metric+'_ligand']=float(np.mean([e[metric] for e in ligand]));p[metric+'_delta']=p[metric+'_ligand']-p[metric+'_control']
            paired.append(p);pairs.append(p)
        if not paired:continue
        metrics={m:clustered_ci([p[m+'_delta'] for p in paired],[p['target_group'] for p in paired]) for m in METRICS}
        means={c:{m:float(np.mean([p[m+'_'+c] for p in paired])) for m in METRICS} for c in ['control','ligand']}
        replicate_means={c:{str(rep):float(np.mean([e['net_reward'] for e in episodes if e['arm']==arm and e['condition']==c and e['replicate']==rep and e['environment'] in {p['environment'] for p in paired}])) for rep in [1,2,3]} for c in ['control','ligand']}
        # Original full-suite scores are descriptive, not substituted controls.
        h=[e for e in historical if e['arm']==arm];new_control=[e for e in episodes if e['arm']==arm and e['condition']=='control']
        hybrid=[e for e in episodes if e['arm']==arm and ((e['environment'] in eligible and e['condition']=='ligand') or (e['environment'] not in eligible and e['condition']=='control'))]
        summary.append(dict(arm=arm,paired_environments=len(paired),means=means,differences=metrics,replicate_net_reward_means=replicate_means,
            environment_wins=sum(p['net_reward_delta']>1e-9 for p in paired),environment_ties=sum(abs(p['net_reward_delta'])<=1e-9 for p in paired),environment_losses=sum(p['net_reward_delta']< -1e-9 for p in paired),
            historical_suite_mean=float(np.mean([float(e['net_reward']) for e in h])) if h else None,
            fresh_control_suite_mean=float(np.mean([e['net_reward'] for e in new_control])),
            ligand_where_available_suite_mean=float(np.mean([e['net_reward'] for e in hybrid]))))
    save(b.ROOT/'paired-environments.json',pairs)
    result=dict(status='complete' if final else 'partial',completed_episodes=len(episodes),planned_episodes=len(b.jobs()),eligible_environments=len(eligible),
        summary=summary,interpretation='Primary effect is supplied named ligand context versus fresh matched control. Astra-derived candidate selection; no claim that model training memorization is isolated.',
        full_suite_treatment='Uses ligand condition where an anchor exists and the SAME control results elsewhere; these are not extra independent treatment runs.',
        bootstrap='10000 target-group resamples, environment-weighted mean after averaging three repeats. 95% intervals descriptive; 98.333% intervals simultaneous for the three model primary reward effects.',
        historical_limitation='Labels, assay descriptions, app release and time/backend may differ; historical contrasts do not isolate ligand effects.',
        usage_scope='Token and latency totals cover normalized completed response records; failed transport attempts and queue time are not included. Missing elapsed metadata is counted separately in per_episode.csv.')
    save(b.ROOT/'results.json',result)
    lines=['VERIFIED LIGAND CONTEXT BENCHMARK',f"{len(episodes)}/{len(b.jobs())} episodes; {len(eligible)}/100 environments with an eligible ligand.",
        'Three repeats; primary comparison against freshly rerun corrected-context controls.',
        '', 'Model | Control reward | Ligand reward | Paired change | 95% target-cluster CI | W/T/L']
    for s in summary:
        d=s['differences']['net_reward'];lo,hi=d['ci95'];lines.append(f"{s['arm']} | {s['means']['control']['net_reward']:.4f} | {s['means']['ligand']['net_reward']:.4f} | {d['mean']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {s['environment_wins']}/{s['environment_ties']}/{s['environment_losses']}")
    lines+=['',result['interpretation'],result['full_suite_treatment'],result['historical_limitation']]
    (b.ROOT/'RESULTS.txt').write_text('\n'.join(lines)+'\n');print(json.dumps(result))
    if final:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained')
        colors=['#5b52a3','#218c8d','#bd6e28']
        for i,s in enumerate(summary):
            d=s['differences']['net_reward'];m=d['mean'];lo,hi=d['ci95'];wide=d['ci_simultaneous_three_models']
            ax.plot(wide,[i,i],color=colors[i],alpha=.4,lw=2)
            ax.errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt='o',color=colors[i],capsize=5,lw=3)
        ax.axvline(0,color='#555555',ls='--',lw=1)
        ax.set_yticks(range(len(summary)),[s['arm'] for s in summary]);ax.invert_yaxis()
        ax.set_xlabel('Ligand-context reward minus matched-control reward')
        ax.set_title(f"Verified ligand context: {len(eligible)} eligible environments\nThree repeats; bootstrap clusters by target",loc='left',fontsize=12)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15)
        fig.text(.99,.01,'Thick: 95% CI  •  Thin: simultaneous intervals for three model effects',ha='right',fontsize=8)
        fig.savefig(b.ROOT/'paired-effect.png',dpi=200,bbox_inches='tight');fig.savefig(b.ROOT/'paired-effect.pdf',bbox_inches='tight');plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');a=p.parse_args();report(a.final)
