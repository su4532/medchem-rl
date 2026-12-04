"""Render individual paired rollout-seed means; never run model evaluations.

Each point averages ten campaigns for one rollout seed. Sample SD describes
variation across these five means, not across independent training runs. The
existing paired hierarchical-bootstrap interval describes a different quantity:
uncertainty in the between-model difference across campaigns and paired seeds.
"""
import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def seed_means(path):
    rows=list(csv.DictReader(path.open()))
    indexed={}
    for row in rows:
        key=(row['arm'],row['environment_id'],int(row['seed']))
        if key in indexed:raise ValueError('Duplicate episode')
        indexed[key]=float(row['elite_recall_percent'])
    seeds=sorted({s for a,e,s in indexed})
    environments={e for a,e,s in indexed}
    if len(seeds)!=5 or len(environments)!=10:raise ValueError('Expected five seeds and ten campaigns')
    result={}
    for arm in ['base','selected']:
        result[arm]=[statistics.mean(indexed[arm,e,s] for e in environments) for s in seeds]
    if len(indexed)!=100:raise ValueError('Incomplete or extra episodes')
    return seeds,result


def main(output):
    colors=['#3d78a6','#d18130','#8a5ca5','#4a9774','#c45b75']
    offsets=[-.10,-.025,.05,.125,.20]
    fig,axes=plt.subplots(1,2,figsize=(12.6,6.6),sharey=True)
    fig.subplots_adjust(top=.77,bottom=.29,left=.075,right=.985,wspace=.14)
    fig.suptitle('Untrained vs best validation-selected checkpoint',x=.075,y=.98,ha='left',fontsize=20,fontweight='bold')
    fig.text(.075,.915,'Each dot averages 10 campaigns · five paired rollout seeds · fixed 5% assay allowance',fontsize=12,color='#505b64')
    numeric={}
    for ax,phase,title in zip(axes,['validation','test'],['Fresh-seed validation','Held-out test']):
        seeds,values=seed_means(output/phase/'episodes.csv')
        report=json.loads((output/phase/'comparison.json').read_text())
        numeric[phase]={}
        for index,color in enumerate(colors):
            ax.plot([offsets[index],1+offsets[index]],
                    [values['base'][index],values['selected'][index]],color=color,alpha=.45,lw=1.2,zorder=2)
        for x,arm in enumerate(['base','selected']):
            mean=statistics.mean(values[arm]);sd=statistics.stdev(values[arm])
            if abs(mean-report[arm]['mean_elite_recall_percent'])>1e-9:raise ValueError('Mean disagrees with audited report')
            numeric[phase][arm]=dict(seeds=seeds,seed_means=values[arm],mean=mean,sample_sd=sd)
            ax.scatter([x+v for v in offsets],values[arm],c=colors,s=62,edgecolors='white',linewidths=.8,zorder=4)
            ax.errorbar(x-.24,mean,yerr=sd,fmt='D',color='#202d37',markersize=6,capsize=5,lw=1.8,zorder=5)
            ax.text(x,17.9,f'{mean:.2f}% ± {sd:.2f}%',ha='center',fontsize=12,fontweight='bold',color='#202d37')
        ax.set_title(title,fontsize=14,fontweight='bold',pad=35)
        ax.set_xticks([0,1],['Untrained','Best checkpoint'])
        ax.set_xlim(-.57,1.47);ax.set_ylim(0,19)
        ax.set_yticks([0,5,10,15]);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        lo,hi=report['paired_hierarchical_bootstrap95']
        ax.set_xlabel(f"Mean change: {report['recall_change_pp']:+.2f} percentage points\n95% paired bootstrap interval: [{lo:+.2f}, {hi:+.2f}] pp",fontsize=10,labelpad=16)
    axes[0].set_ylabel('Mean elite recall (%)',fontsize=12)
    handles=[Line2D([0],[0],marker='o',color=c,label=f'Seed {i+1}',markersize=6,lw=1) for i,c in enumerate(colors)]
    handles.append(Line2D([0],[0],marker='D',color='#202d37',label='Mean ± 1 SD',markersize=5,lw=1.5))
    fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.065,.11),ncol=6,frameon=False,fontsize=10)
    fig.text(.075,.085,'Colors connect matching rollout seeds within each panel. Error bars show seed SD, not confidence intervals.',fontsize=10,color='#505b64')
    fig.text(.075,.047,'One trained model; these are rollout repeats, not five independent training runs. Both paired intervals include zero.',fontsize=10,color='#505b64')
    fig.savefig(output/'confirmation.png',dpi=180,facecolor='white');plt.close(fig)
    (output/'seed-variance.json').write_text(json.dumps(numeric,indent=2)+'\n')
    print('Updated',output/'confirmation.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output)
