"""Matched first-eight-campaign comparison; no checkpoint cherry-picking or API calls."""
import json
from pathlib import Path
import shutil
import statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
ROOT=Path('/home/adityashah/cluster-results/local/medchem-rl/rtg-sweep-20261204')

def read(p):return json.loads(p.read_text())

def records(name,phase):
 p=ROOT/'screens'/name/'evaluations'/phase
 result=[read(f) for f in p.glob('*/sample-*/result.json')]
 assert len(result)==20 and len({r['environment_id'] for r in result})==10
 return {(r['environment_id'],r['seed']):r['elite_recall_percent'] for r in result}


def interval(first,second):
 keys=sorted(first);assert set(first)==set(second)
 envs=sorted({e for e,s in keys});seeds=sorted({s for e,s in keys})
 delta=np.array([[first[e,s]-second[e,s] for s in seeds] for e in envs])
 rng=np.random.default_rng(20261204);n,k=delta.shape
 clusters=rng.integers(n,size=(20000,n));repeats=rng.integers(k,size=(20000,n,k))
 means=delta[clusters[:,:,None],repeats].mean(axis=(1,2))
 return float(delta.mean()),np.quantile(means,[.025,.975]).tolist()


def main():
 arms=[records('10pct_low_lr','base-validation'),records('10pct_low_lr','group-008'),records('10pct_progress_bonus','group-008')]
 assert all(set(a)==set(arms[0]) for a in arms)
 means=[statistics.mean(a.values()) for a in arms];seeds=sorted({s for e,s in arms[0]})
 seedmeans=[[statistics.mean(v for (e,s),v in a.items() if s==seed) for seed in seeds] for a in arms]
 comparisons=[interval(arms[2],arms[0]),interval(arms[2],arms[1])]
 data=dict(allowance_percent=10,training_campaigns=8,rollouts_per_training_campaign=8,validation_campaigns=10,validation_rollout_seeds=seeds,
  means=dict(zip(['untrained','elite_only','potency_bonus'],means)),seed_means=dict(zip(['untrained','elite_only','potency_bonus'],seedmeans)),
  bonus_vs_untrained=dict(change_pp=comparisons[0][0],paired_bootstrap95=comparisons[0][1]),bonus_vs_elite_only=dict(change_pp=comparisons[1][0],paired_bootstrap95=comparisons[1][1]),
  caveat='Fixed checkpoint after same first eight campaigns, one training seed, two evaluation rollout seeds. Validation only. Paired hierarchical bootstrap resamples campaigns then paired seeds. Both intervals include zero; improvement is not established. Elite recall excludes auxiliary training reward.')
 (ROOT/'potency-bonus.json').write_text(json.dumps(data,indent=2)+'\n')
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 fig,(ax,bx)=plt.subplots(1,2,figsize=(12.8,5.9),gridspec_kw={'width_ratios':[1.15,1]})
 colors=['#b8c0c5','#6586a5','#268573'];labels=['Untrained','Elite-only\ntraining','Potency-bonus\ntraining']
 bars=ax.bar(range(3),means,color=colors,width=.58,zorder=2)
 for i,v in enumerate(means):ax.text(i,v+.7,f'{v:.2f}%',ha='center',fontweight='bold',fontsize=13)
 markers=['o','D'];seedcolors=['#172f43','#b46a2f'];offsets=[-.12,.12]
 for j,seed in enumerate(seeds):
  vals=[a[j] for a in seedmeans]
  ax.scatter(np.arange(3)+offsets[j],vals,color=seedcolors[j],marker=markers[j],s=46,zorder=4,edgecolors='white',linewidths=.6)
 ax.set_xticks(range(3),labels);ax.set_ylim(0,33);ax.set_ylabel('Mean elite recall (%)');ax.set_title('Observed validation score',loc='left',fontweight='bold',pad=14)
 ax.grid(axis='y',alpha=.15,zorder=0);ax.set_axisbelow(True)
 handles=[Line2D([0],[0],marker=markers[j],color='none',markerfacecolor=seedcolors[j],markersize=6,label=f'Rollout seed {j+1}') for j in range(2)]
 ax.legend(handles=handles,loc='upper left',frameon=False,fontsize=9)
 for y,(point,(lo,hi)) in zip([1,0],comparisons):
  bx.errorbar(point,y,xerr=[[point-lo],[hi-point]],fmt='o',color='#268573',markersize=9,capsize=5,linewidth=2)
  bx.annotate(f'{point:+.2f} pp',xy=(point,y),xytext=(0,15),textcoords='offset points',ha='center',fontweight='bold',fontsize=12)
 bx.axvline(0,color='#747b80',linestyle='--',lw=1)
 bx.set_yticks([1,0],['Bonus vs\nuntrained','Bonus vs\nelite-only']);bx.set_ylim(-.55,1.7)
 bx.set_xlabel('Difference in elite recall (percentage points)');bx.set_title('Estimated bonus-arm improvement',loc='left',fontweight='bold',pad=14)
 bx.grid(axis='x',alpha=.15);bx.set_axisbelow(True)
 bx.text(.02,.98,'Bars: 95% paired hierarchical bootstrap',transform=bx.transAxes,va='top',fontsize=9,color='#59646d')
 fig.suptitle('Potency bonus: promising early signal, still uncertain',x=.065,ha='left',fontsize=18,fontweight='bold',y=.98)
 fig.text(.065,.902,'Same 10% assay allowance for all models · score counts only elite compounds',fontsize=11,color='#53616b')
 fig.text(.065,.095,'Both trained models: same first 8 campaigns, 8 attempts per campaign; learning rate 3e−6.',fontsize=10,color='#53616b')
 fig.text(.065,.056,'Validation: 10 campaigns × 2 rollout seeds; one training seed. Both intervals cross zero; fresh-seed confirmation is pending.',fontsize=9.5,color='#53616b')
 fig.subplots_adjust(left=.065,right=.97,top=.79,bottom=.25,wspace=.5)
 fig.savefig(ROOT/'potency-bonus.png',dpi=190,facecolor='white');plt.close(fig)
 for filename in ['potency-bonus.png','potency-bonus.json']:shutil.copyfile(ROOT/filename,HERE/'sweep'/filename)
 print(json.dumps(data,indent=2))

if __name__=='__main__':main()
