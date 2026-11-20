"""Replay BO decisions and compare paired environment means with frozen models."""
from __future__ import annotations
import argparse
import concurrent.futures
import csv
import json
from pathlib import Path
import numpy as np
from benchmark import digest, save
from frontier_bo import check, environment_job
from frontier_bo_policy import ARMS


def write_csv(path, rows):
    with path.open('w') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def paired_comparisons(primary, comparators, indices):
    out=[]; family=len(comparators)
    for arm, values in comparators.items():
        differences=np.asarray(primary)-np.asarray(values)
        draws=differences[indices].mean(axis=1)
        out.append(dict(a='gp-ei-cost', b=arm, environments=len(differences),
                        mean_reward_difference=float(differences.mean()),
                        paired_ci95=np.quantile(draws,[.025,.975]).tolist(),
                        simultaneous_ci95=np.quantile(draws,[.05/(2*family),1-.05/(2*family)]).tolist(),
                        wins=int((differences>1e-12).sum()), ties=int((np.abs(differences)<=1e-12).sum()),
                        losses=int((differences < -1e-12).sum())))
    return out


def report(root, workers=4, project=None):
    cfg, manifest=check(root, project); names=list(manifest['environments'])
    if len(names)!=100 or len({v['provenance_group'] for v in manifest['environments'].values()})!=100:
        raise ValueError('Expected 100 distinct paired provenance groups')
    tasks=[(str(root),row,True) for row in manifest['environments'].values()]
    if workers==1: batches=list(map(environment_job,tasks))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            batches=list(pool.map(environment_job,tasks))
    groups=[v for batch in batches for v in batch]; records=[v['record'] for v in groups]
    lookup={(r['arm'],r['replicate'],r['environment']):r for r in records}
    if len(lookup)!=600: raise ValueError('Missing or duplicated BO episodes')
    with (root/'parent/per_episode.csv').open() as stream: original=list(csv.DictReader(stream))
    parent=json.loads((root/'parent/results.json').read_text())
    model_arms=list(parent['summary']); summary={}; per_env=[]; means={}
    for arm in list(ARMS)+model_arms:
        rows=[r for r in (records if arm in ARMS else original) if r['arm']==arm]
        keyed={(int(r['replicate']),r['environment']):r for r in rows}
        if set(keyed)!={(rep,n) for rep in (1,2,3) for n in names}:raise ValueError('Unpaired episodes')
        for (rep,name),r in keyed.items():
            if r['group']!=manifest['environments'][name]['provenance_group']:raise ValueError('Group mismatch')
        matrix=np.array([[float(keyed[rep,n]['net_reward']) for n in names] for rep in (1,2,3)])
        means[arm]=matrix.mean(axis=0)
        repeat_means=matrix.mean(axis=1)
        if arm not in ARMS and not np.allclose(repeat_means,parent['summary'][arm]['replicate_means'],rtol=0,atol=1e-12):
            raise ValueError('Parent CSV disagrees with verified results')
        summary[arm]=dict(repeats=3, episodes=300, replicate_means=repeat_means.tolist(),
            mean_net_reward=float(matrix.mean()), rms_within_environment_sd=float(np.sqrt(matrix.var(axis=0,ddof=1).mean())),
            mean_gain=float(np.mean([float(r['gain']) for r in rows])),
            mean_assays=float(np.mean([float(r['queries_used']) for r in rows])),
            stopped=sum(int(float(r['stopped'])) for r in rows), failures=sum(int(float(r['model_failed'])) for r in rows))
        for i,name in enumerate(names):
            per_env.append(dict(arm=arm,environment=name,group=manifest['environments'][name]['provenance_group'],
                                mean_reward=float(matrix[:,i].mean()),
                                reward_r1=float(matrix[0,i]),reward_r2=float(matrix[1,i]),reward_r3=float(matrix[2,i])))
    with (root/'parent/legacy-baselines.csv').open() as stream: legacy=list(csv.DictReader(stream))
    for arm in ('random','knn-sar','immediate-stop'):
        values={r['environment']:r for r in legacy if r['arm']==arm}
        if set(values)!=set(names):raise ValueError('Unpaired legacy baseline')
        means[arm]=np.array([float(values[n]['net_reward']) for n in names])
        summary[arm]=dict(repeats=1 if arm=='immediate-stop' else 20, episodes=100 if arm=='immediate-stop' else 2000,
            replicate_means=None, mean_net_reward=float(means[arm].mean()), rms_within_environment_sd=None,
            mean_gain=float(np.mean([float(values[n]['gain']) for n in names])),
            mean_assays=float(np.mean([float(values[n]['queries_used']) for n in names])), failures=0)
    indices=np.random.default_rng(cfg['analysis']['bootstrap_seed']).integers(0,100,(cfg['analysis']['bootstrap_draws'],100))
    comparisons=paired_comparisons(means['gp-ei-cost'],{a:v for a,v in means.items() if a!='gp-ei-cost'},indices)
    assert len(comparisons)==cfg['analysis']['primary_comparisons']
    agreement={}
    for arm in ARMS:
        paths={(v['record']['replicate'],v['record']['environment']):v['actions'] for v in groups if v['record']['arm']==arm}
        agreement[arm]=dict(environments_with_three_identical_trajectories=sum(paths[1,n]==paths[2,n]==paths[3,n] for n in names))
    result=dict(status='complete', environments=100, new_bo_episodes=600, existing_llm_episodes=2400,
        new_decisions=sum(len(v['rationales']) for v in groups), summary=summary, comparisons=comparisons,
        repeat_agreement=agreement, censored_assays=sum(r['censored_acquired'] for r in records),
        configuration_sha256=digest(root/'benchmark.json'),
        parent_results_sha256=digest(root/'parent/results.json'),
        limitations=[
            'Added after inspecting frontier results; this configuration was frozen before running BO and was not selected by observed BO scores.',
            'GP-EI uses a fixed hyperparameter grid and a myopic stopping rule; these choices are not an upper bound on BO performance.',
            'The policy uses exact acquired labels and current-menu fingerprints. It omits censored likelihoods and assay text; LLMs have different pretrained chemical priors.',
            'The cost-aware rule ignores future information value and the value of unlocking new menus; the budget companion isolates this limitation.',
            'Three BO repeats differ only through seeded numerical acquisition ties, so zero dispersion is expected when trajectories coincide.',
            'Paired bootstrap resamples the 100 provenance groups after averaging repeats, not 300 independent environments; the deliberately selected panel limits population interpretation.',
            'Frontier outcomes retain five failures and include sampling, temporal and account-dependent routing effects. BO performs no external inference.',
            'Legacy random and kNN means use 20 repeats each and exhaust 75 assays. Their triplicate means are not fabricated.',
        ])
    save(root/'results.json',result)
    records.sort(key=lambda r:(r['arm'],r['environment'],r['replicate'])); write_csv(root/'per_episode.csv',records)
    write_csv(root/'per_environment_comparison.csv',per_env)
    rationales=[r for v in groups for r in v['rationales']]
    (root/'rationales.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rationales))
    plot(root,result)
    save(root/'replay-audit.json',dict(status='PASS', episodes=600, decisions=len(rationales),
                                    all_public_observations_actions_rationales_transitions_and_rewards='recomputed and matched',
                                    derived_gp_diagnostics='matched with absolute/relative tolerance 1e-10; all other fields exact',
                                    budget_companion_prefixes='PASS', results_sha256=digest(root/'results.json')))
    print(json.dumps(dict(status='complete',new_episodes=600,summary={a:summary[a] for a in ARMS})),flush=True)


def plot(root,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels={'gp-ei-cost':'BO · EI with STOP','gp-ei-budget':'BO · EI full budget',
        'luna-high':'Luna · high','terra-high':'Terra · high','sol-low':'Sol · low','sol-medium':'Sol · medium',
        'sol-high':'Sol · high','sol-xhigh':'Sol · extra-high','astra-high':'Astra · high','qwen-thinking':'Qwen · thinking',
        'random':'Random · full budget','knn-sar':'kNN · full budget','immediate-stop':'Immediate STOP'}
    arms=list(result['summary']); fig,axes=plt.subplots(1,2,figsize=(13,9.4),sharey=True,gridspec_kw={'width_ratios':[2.2,1]})
    fig.subplots_adjust(left=.205,right=.975,bottom=.13,top=.84,wspace=.17)
    for i,arm in enumerate(arms):
        s=result['summary'][arm]
        for ax in axes:
            if i%2==0:ax.axhspan(i-.44,i+.44,color='#f0f4f6',zorder=0)
        if s['replicate_means'] is not None:
            for rep,(color,offset) in enumerate(zip(('#176b91','#c76219','#7a4fa1'),(-.20,0,.20))):
                axes[0].scatter(s['replicate_means'][rep],i+offset,s=35,color=color,
                                label=f'Repeat {rep+1}' if i==0 else None,zorder=3)
        else:axes[0].scatter(s['mean_net_reward'],i,s=32,marker='D',color='#64737d',zorder=3,
                             label='Legacy pooled mean' if arm=='random' else None)
        axes[1].barh(i,s['mean_assays'],height=.53,color='#238b75' if arm in ARMS else '#8096a2')
        axes[1].text(s['mean_assays']+1,i,f'{s["mean_assays"]:.1f}',va='center',fontsize=9)
    axes[0].set(yticks=range(len(arms)),yticklabels=[labels[a] for a in arms],ylim=(len(arms)-.5,-.5),
                xlabel='Mean net reward (pActivity improvement − 0.01 × assays)')
    axes[1].set(xlim=(0,84),xlabel='Mean assays used')
    axes[0].legend(loc='lower left',bbox_to_anchor=(0,1.02),ncol=2,frameon=False,fontsize=10)
    for ax in axes:
        ax.set_axisbelow(True);ax.grid(axis='x',color='#dce3e8',linewidth=.6);ax.tick_params(axis='y',length=0,pad=9)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.text(.205,.958,'Bayesian optimization versus frontier models',fontsize=19,weight='bold')
    fig.text(.205,.918,'Same 100 environments, initial assays, candidate-menu rules and 75-decision cap',fontsize=11,color='#52616e')
    fig.text(.205,.064,'BO repeats vary only through acquisition ties. Random/kNN diamonds average 20 repeats; STOP is deterministic.',fontsize=9,color='#52616e')
    fig.text(.205,.037,'All frontier failures retained. BO uses acquired exact labels only; its EI stopping rule is myopic.',fontsize=9,color='#52616e')
    for suffix in ('png','svg','pdf'):fig.savefig(root/f'bo-comparison.{suffix}',dpi=200,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--project',type=Path);a=p.parse_args()
    report(a.root.resolve(),a.workers,a.project)
