"""Draw the exact empirical cumulative recall from completed assay events."""
from pathlib import Path
import runpy
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
import numpy as np
D=Path(__file__).resolve().parent
v=runpy.run_path(str(D/'replay.py'))
rows,labels,arms,summary=[v[x] for x in ('rows','labels','arms','summ')]
ink,muted,grid='#142A40','#4B6172','#DFE7ED'
colors=['#8052BB','#007B70']
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11.5,'text.color':ink,
                     'xtick.color':muted,'ytick.color':muted,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.left':False,
                     'axes.spines.right':False,'axes.spines.bottom':False})
fig=plt.figure(figsize=(13,6.15),facecolor='white')
fig.text(.045,.917,'Elite recall by token budget and assay count',fontsize=22,weight='bold')
fig.text(.046,.853,'Full-context replay  ·  8 held-out targets  ×  8 paired seeds  ·  20% assay allowance',fontsize=12.5,color=muted)
fig.legend([Line2D([],[],color=colors[i],lw=3) for i in range(2)],
           ['Base Inkling  ·  effort 0.58','PPO 300  ·  effort 0.05'],ncol=2,
           frameon=False,loc='center left',bbox_to_anchor=(.036,.789),columnspacing=2)
a=fig.add_axes([.084,.218,.432,.442])
b=fig.add_axes([.597,.218,.357,.442])
for ax,title in [(a,'Same generated-token ceiling'),(b,'Same number of new assays')]:
    ax.set_title(title,fontsize=14,fontweight='bold',color=ink,pad=15,loc='left')
    ax.set_ylim(0,26)
    ax.set_yticks([0,5,10,15,20,25])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda z,pos:f'{z:.0f}%'))
    ax.tick_params(axis='both',length=0,pad=7,labelsize=10.8)
    ax.grid(axis='y',color=grid,lw=.8)
    ax.set_axisbelow(True)
a.set_xlim(0,206000)
a.set_xticks([0,32768,65536,98304,137171,172000,204800],['0','32.8k','65.5k','98.3k','137.2k','172k','205k'])
a.set_xlabel('Total generated tokens allowed per rollout',labelpad=10,color=muted)
b.set_xlim(0,19.4)
b.set_xticks([0,3,6,9,12,15,19])
b.set_xlabel('Completed assays after the starting measurement',labelpad=10,color=muted)
for cap in [32768,137171]:a.axvline(cap,ls=(0,(3,3)),lw=1.15,c='#7B8FA1')
for i,arm in enumerate(arms):
    name=['base','ppo'][i]
    color=colors[i]
    events=sorted((n,100*h/e['elites']/len(labels)/len(rows[arm,t])) for t in labels
                  for e in rows[arm,t] for n,h in e['completions'] if h)
    x,y=zip(*events)
    xx=np.r_[0,x,340000]
    yy=np.r_[0,np.cumsum(y),sum(y)]
    a.step(xx,yy,where='post',lw=2.4,color=color)
    for cap in (32768,137171):
        z=next(r[name+'_recall_pct'] for r in summary if r['limit']==cap)
        assert np.isclose(z,yy[np.searchsorted(xx,cap,side='right')-1])
        a.scatter(cap,z,s=47,color=color,edgecolors='white',lw=1,zorder=3)
        a.annotate(f'{z:.2f}%',(cap,z),(-6,8) if i else (9,-20),textcoords='offset points',
                   color=color,fontsize=10.8,fontweight='bold',ha='right' if i else 'left',
                   bbox=dict(fc='white',alpha=.9,ec='none',pad=0.4))
    yc=[0]+[r[name+'_recall_pct'] for r in summary if r['type']=='assays']
    b.plot(range(20),yc,lw=2.2,marker='o',markersize=4,color=color)
    b.annotate(f'{yc[-1]:.2f}%',(19,yc[-1]),(3,9) if not i else (3,-26),textcoords='offset points',
               ha='right',color=color,fontweight='bold',fontsize=11)
fig.text(.046,.042,'Only completed assays earn credit. Every rollout reached 19 new assays. Token totals include reasoning and exclude prompt processing.',fontsize=10.4,color=muted)
for ext in ('pdf','png'):fig.savefig(D/('recall-by-budget.'+ext),dpi=145)
