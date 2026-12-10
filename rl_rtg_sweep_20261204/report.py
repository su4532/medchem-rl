"""Offline sweep diagnostics. No API requests; retain incomplete/failure status."""
import json
from pathlib import Path
import statistics
import sys


def read(p):return json.loads(p.read_text())


def report(root):
    rows=[]
    for run in sorted((root/'screens').glob('*')):
        if not (run/'progress.json').exists():continue
        p=read(run/'progress.json');metrics=[read(f) for f in sorted((run/'training').glob('group-*/metrics.json'))]
        gradients=[]
        for f in (run/'training').glob('group-*/optimizer.json'):
            x=read(f).get('metrics',{}).get('unclipped_grad_l2:mean')
            if x is not None:gradients.append(x)
        curve=[]
        for d in (run/'evaluations').glob('*'):
            if not (d/'summary.json').exists() or d.name.startswith('probe'):continue
            summary=read(d/'summary.json')
            episodes=[read(f) for f in d.glob('*/sample-*/result.json')]
            seeds=sorted({r['seed'] for r in episodes})
            seed_means=[statistics.mean(r['elite_recall_percent'] for r in episodes if r['seed']==s) for s in seeds]
            curve.append(dict(phase=d.name,group=0 if d.name=='base-validation' else int(d.name.split('-')[-1]),
                recall_percent=summary['mean_elite_recall_percent'],rollout_seed_means=seed_means,
                rollout_seed_sd=statistics.stdev(seed_means) if len(seed_means)>1 else 0))
        rows.append(dict(name=run.name,progress=p,completed_metric_groups=len(metrics),
            zero_reward_groups=sum(m['zero_reward_group'] for m in metrics),
            optimizer_steps=sum(m['optimizer_step'] for m in metrics),
            gradient_median=statistics.median(gradients) if gradients else None,
            gradient_max=max(gradients) if gradients else None,curve=sorted(curve,key=lambda x:x['group'])))
    (root/'diagnostics.json').write_text(json.dumps(rows,indent=2)+'\n')
    if not any(r['curve'] for r in rows):return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for r in rows:
        curve=r['curve']
        if not curve:continue
        baseline=next((v['recall_percent'] for v in curve if v['group']==0),None)
        if baseline is None:continue
        axes[0].plot([v['group'] for v in curve],[v['recall_percent']-baseline for v in curve],marker='o',label=r['name'])
        seedvars=[v['rollout_seed_sd'] for v in curve]
        axes[0].errorbar([v['group'] for v in curve],[v['recall_percent']-baseline for v in curve],yerr=seedvars,fmt='none',alpha=.4,capsize=3)
    axes[0].axhline(0,c='gray',lw=1);axes[0].set(xlabel='Campaign groups completed',ylabel='Elite recall gain over matched untrained model (pp)',title='Validation learning curves · bars = rollout-seed SD')
    axes[0].legend(fontsize=7)
    names=[r['name'] for r in rows];x=list(range(len(rows)))
    axes[1].barh(x,[r['optimizer_steps'] for r in rows],label='Learning update')
    axes[1].barh(x,[r['zero_reward_groups'] for r in rows],left=[r['optimizer_steps'] for r in rows],color='#adadad',label='Zero-reward group')
    axes[1].barh(x,[max(0,r['completed_metric_groups']-r['optimizer_steps']-r['zero_reward_groups']) for r in rows],left=[r['optimizer_steps']+r['zero_reward_groups'] for r in rows],color='#e0c17d',label='Equal positive returns; no update')
    axes[1].set_yticks(x,names,fontsize=8);axes[1].set(xlabel='Completed campaign groups',title='Is training receiving a usable signal?');axes[1].legend(fontsize=8)
    for a in axes:a.spines[['top','right']].set_visible(False)
    fig.suptitle('Exploratory screen · same 16 training campaigns · 10 validation campaigns × 2 seeds\nEach variant uses its own allowance/prompt-matched baseline; one training seed',fontsize=10)
    fig.tight_layout();fig.savefig(root/'comparison.png',dpi=170);plt.close(fig)


if __name__=='__main__':report(Path(sys.argv[1]))
