"""Compare the dev-selected BO policy, fixed ablations, v1, and frontier models."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from benchmark import digest,save
from frontier_bo_acquisition import check,csv_write


def analysis_plan(root):
    value=dict(primary='Development-selected configuration minus original gp-ei-cost on the same 100 groups.',
        secondary='Selected configuration versus every other displayed arm; Bonferroni across this comparison family.',
        repeats='Average three repeats within each environment before paired differences.',
        bootstrap=dict(draws=50000,seed=20261110,unit='provenance group/environment',percentile=True),
        descriptive='Three repeat means, gross gain, assay count, RMS within-environment SD, wins/ties/losses.',
        caveat='The original 100 results had been seen before this method development; not a pristine unseen holdout.',
        source_sha256=digest(__file__))
    path=root/'analysis-plan.json'
    if path.exists():
        if json.loads(path.read_text())!=value: raise ValueError('Analysis plan changed')
    else:
        if (root/'evaluation/per_episode.csv').exists(): raise ValueError('Freeze analysis before evaluation')
        save(path,value)


def report(root,project=None):
    analysis_plan(root);cfg,manifest,arms=check(root,'evaluation',project)
    selection=json.loads((root/'selection.json').read_text());primary=selection['selected_config']
    audit=json.loads((root/'evaluation/replay-audit.json').read_text())
    if audit['status']!='PASS' or audit['per_episode_sha256']!=digest(root/'evaluation/per_episode.csv'):
        raise ValueError('Replay required')
    def read(p):
        with p.open() as f:return list(csv.DictReader(f))
    new=read(root/'evaluation/per_episode.csv');old=read(root/'parents/bo-v1-episodes.csv')
    models=read(root/'parents/frontier-episodes.csv')
    old_results=json.loads((root/'parents/bo-v1-results.json').read_text())
    model_results=json.loads((root/'parents/frontier-results.json').read_text())
    names=list(manifest['environments']);summary={};means={};per_environment=[]
    comparison_arms=arms+['gp-ei-cost','gp-ei-budget']+list(model_results['summary'])
    for arm in comparison_arms:
        rows=[r for r in new+old+models if r['arm']==arm]
        keyed={(int(r['replicate']),r['environment']):r for r in rows}
        if len(rows)!=300 or set(keyed)!={(rep,n) for rep in (1,2,3) for n in names}: raise ValueError('Unpaired rows')
        if any(r['group']!=manifest['environments'][r['environment']]['provenance_group'] for r in rows): raise ValueError('Group mismatch')
        matrix=np.array([[float(keyed[rep,n]['net_reward']) for n in names] for rep in (1,2,3)])
        means[arm]=matrix.mean(axis=0)
        summary[arm]=dict(replicate_means=matrix.mean(axis=1).tolist(),mean_net_reward=float(matrix.mean()),
            mean_gain=float(np.mean([float(r['gain']) for r in rows])),
            mean_assays=float(np.mean([float(r['queries_used']) for r in rows])),
            rms_within_environment_sd=float(np.sqrt(matrix.var(axis=0,ddof=1).mean())),
            stopped=sum(int(float(r['stopped'])) for r in rows),failures=sum(int(float(r['model_failed'])) for r in rows))
        if arm not in arms:
            reference=(old_results if arm.startswith('gp-') else model_results)['summary'][arm]
            if not np.allclose(summary[arm]['replicate_means'],reference['replicate_means'],rtol=0,atol=1e-12):
                raise ValueError('Parent reference differs')
        for i,n in enumerate(names):
            per_environment.append(dict(arm=arm,environment=n,group=manifest['environments'][n]['provenance_group'],
                mean_reward=float(means[arm][i]),reward_r1=matrix[0,i],reward_r2=matrix[1,i],reward_r3=matrix[2,i]))
    # Binary-m1, if development selects it, is the original primary policy.
    indices=np.random.default_rng(20261110).integers(0,100,(50000,100));family=len(summary)-1;comparisons=[]
    for arm in comparison_arms:
        if arm==primary:continue
        d=means[primary]-means[arm];draws=d[indices].mean(axis=1)
        comparisons.append(dict(a=primary,b=arm,mean_reward_difference=float(d.mean()),
            paired_ci95=np.quantile(draws,[.025,.975]).tolist(),
            simultaneous_ci95=np.quantile(draws,[.05/(2*family),1-.05/(2*family)]).tolist(),
            wins=int((d>1e-12).sum()),ties=int((abs(d)<=1e-12).sum()),losses=int((d < -1e-12).sum())))
    result=dict(status='complete',primary=primary,development_environments=24,environments=100,
        new_evaluation_episodes=len(new),new_development_episodes=cfg['expected_development_episodes'],first_round_development_episodes=864,
        summary=summary,comparisons=comparisons,comparison_family=family,
        protocol_sha256=digest(root/'protocol.json'),selection_sha256=digest(root/'selection.json'),
        analysis_plan_sha256=digest(root/'analysis-plan.json'),limitations=cfg['limitations'])
    save(root/'results.json',result);csv_write(root/'per_environment_comparison.csv',per_environment)
    plot(root,result,selection)
    primary_summary=summary[primary];previous=summary['gp-ei-cost']
    contrast=next(c for c in comparisons if c['b']=='gp-ei-cost')
    findings=(f"BO v2 development and comparison\n\nSelected: {primary}\n"
        f"Selected on 24 distinct development source groups in a second 12-configuration round, three repeats (864 episodes); first round also used 864 episodes.\n"
        f"The 100 original environments were excluded from development selection, but their older scores were already seen.\n"
        f"Selection and analysis were frozen before evaluating v2 on those 100 environments.\n\n"
        f"Selected BO: reward {primary_summary['mean_net_reward']:.6f}; gain {primary_summary['mean_gain']:.6f}; assays {primary_summary['mean_assays']:.3f}.\n"
        f"Original BO: reward {previous['mean_net_reward']:.6f}; gain {previous['mean_gain']:.6f}; assays {previous['mean_assays']:.3f}.\n"
        f"Paired difference: {contrast['mean_reward_difference']:.6f}; 95% interval {contrast['paired_ci95']}; simultaneous interval {contrast['simultaneous_ci95']}.\n\n"
        "Method: sparse Morgan counts preserve substructure multiplicities without 2048-bit folding; integer Tanimoto powers 1/2/4 allow sharper activity changes.\n"
        "The count family averages 36 GPs; multiscale averages 108 across binary radius 2 and count radii 2/3. Component weights use acquired-data REML evidence.\n"
        "The binary family is the original predictive method. All use the same fixed amplitude/noise grid and integrated constant mean.\n"
        "First-round stopping multipliers 0.5/1/2/4 did not improve over original BO. Second-round candidates kept STOP at EI <= 0.01 and compared EI, PI margins 0.01/0.10, and UCB mean + 0.5 SD; choices are restricted to candidates with EI > cost.\n"
        "No free warmup assays, API calls, external training labels, hidden graph, or unseen candidate labels enter the policy.\n"
        "All original frontier failures retained. Three repeat means are descriptive; BO repeat variation comes only from acquisition ties.\n\n"
        "Limitations:\n"+'\n'.join('- '+s for s in cfg['limitations'])+'\n\n'
        "References informing alternatives:\nhttps://arxiv.org/abs/2406.07709\nhttps://leojklarner.github.io/gauche/notebooks/bayesian_optimisation_over_molecules.html\n"
        "Sparse RDKit hashes still can collide; do not interpret them as exact collision-free fingerprints.\n")
    (root/'FINDINGS.txt').write_text(findings)
    print(json.dumps(dict(primary=primary,summary=primary_summary,against_original=contrast)),flush=True)


def plot(root,result,selection):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    primary=result['primary'];s=result['summary']
    labels={'gp-ei-cost':'Original BO · EI + STOP','gp-ei-budget':'Original BO · full budget',
            'luna-high':'Luna · high','terra-high':'Terra · high','sol-low':'Sol · low','sol-medium':'Sol · medium',
            'sol-high':'Sol · high','sol-xhigh':'Sol · extra-high','astra-high':'Astra · high','qwen-thinking':'Qwen · thinking'}
    arms=[primary]+[a for a in s if a!=primary]
    for arm in arms:
        if arm not in labels:labels[arm]=f'{"Selected BO" if arm==primary else "BO ablation"} · {arm}'
    fig,axes=plt.subplots(1,2,figsize=(14,9.5),sharey=True,gridspec_kw={'width_ratios':[2.3,1]})
    fig.subplots_adjust(left=.285,right=.97,bottom=.13,top=.84,wspace=.2)
    for i,arm in enumerate(arms):
        for ax in axes:
            if i%2==0:ax.axhspan(i-.44,i+.44,color='#edf3f5',zorder=0)
        for j,(offset,color) in enumerate(zip((-.20,0,.20),('#176b91','#c76219','#7a4fa1'))):
            axes[0].scatter(s[arm]['replicate_means'][j],i+offset,color=color,s=34,label=f'Repeat {j+1}' if i==0 else None)
        axes[1].barh(i,s[arm]['mean_assays'],height=.53,color='#167d68' if arm==primary else '#879da6')
        axes[1].text(s[arm]['mean_assays']+1,i,f"{s[arm]['mean_assays']:.1f}",va='center',fontsize=9)
    axes[0].set(yticks=range(len(arms)),yticklabels=[labels[a] for a in arms],ylim=(len(arms)-.5,-.5),
                xlabel='Mean net reward (pActivity improvement − 0.01 × assays)')
    axes[1].set(xlim=(0,84),xlabel='Mean assays used')
    axes[0].legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=3,frameon=False,fontsize=10)
    for ax in axes:
        ax.grid(axis='x',color='#dde5e8',linewidth=.6);ax.set_axisbelow(True);ax.tick_params(axis='y',length=0,pad=8)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.text(.285,.955,'BO improvement: development-selected comparison',fontsize=17,weight='bold')
    fig.text(.285,.915,'Same 100 environments × three repeats; 75 decisions, optional STOP, identical assay cost',fontsize=10.5,color='#52616e')
    fig.text(.285,.064,'Selection used 24 other source groups. Original-panel scores had been seen before method development.',fontsize=9,color='#52616e')
    fig.text(.285,.037,'Dots show repeat means, not confidence intervals. BO repeats differ only through acquisition ties.',fontsize=9,color='#52616e')
    for ext in ('png','svg','pdf'):fig.savefig(root/f'bo-v2-comparison.{ext}',dpi=180,facecolor='white')
    plt.close(fig)
    table=np.array([[selection['summaries'][f'{f}-{a}']['mean_reward'] for a in ('ei','pi01','pi10','ucb05')] for f in ('binary','count','multiscale')])
    fig,ax=plt.subplots(figsize=(8,4.2));im=ax.imshow(table,cmap='YlGnBu',aspect='auto')
    for i in range(3):
        for j in range(4):
            ax.text(j,i,f'{table[i,j]:.3f}',ha='center',va='center',color='white' if table[i,j]>(table.min()+table.max())/2 else '#172d39')
    ax.set(xticks=range(4),xticklabels=['EI','PI +0.01','PI +0.10','UCB 0.5'],
           yticks=range(3),yticklabels=['Original binary','Sparse count','Multiscale mixture'],xlabel='Acquisition rule (all stop at EI ≤ assay cost)')
    ax.set_title('Second development round · 24 environments × three repeats\nUsed for selection; these scores are optimistic',fontsize=12)
    fig.colorbar(im,ax=ax,label='Mean net reward');fig.tight_layout()
    for ext in ('png','svg','pdf'):fig.savefig(root/f'development-grid.{ext}',dpi=180,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--freeze-only',action='store_true');p.add_argument('--project',type=Path);a=p.parse_args()
    if a.freeze_only: analysis_plan(a.root.resolve())
    else:report(a.root.resolve(),a.project)
