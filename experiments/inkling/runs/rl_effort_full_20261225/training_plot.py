from pathlib import Path
from collections import Counter
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
D=Path(__file__).resolve().parent
data=json.loads((D/'all_groups.json').read_text())
cuts=json.loads((D/'cutoff_credit.json').read_text())
silent=Counter(c['group'] for c in cuts if c['advantage']==0)
x=[]; y=[]; total=[]; neutral=[]
for i in range(24,len(data)+1):
    w=data[i-24:i]
    assert set(Counter(r['target'] for r in w).values())=={3}
    x.append(w[-1]['update'])
    y.append(sum(r['tokens'] for r in w)/sum(r['turns'] for r in w))
    total.append(100*sum(r['cutoffs'] for r in w)/192)
    neutral.append(100*sum(silent[r['group']] for r in w)/192)
fig,(a,b)=plt.subplots(2,1,figsize=(10.5,6.5),dpi=170,sharex=True)
fig.subplots_adjust(left=.105,right=.866,top=.775,bottom=.19,hspace=.43)
ink='#16253b';teal='#037d76';red='#b2462a';grey='#5e6b81'
fig.text(.035,.936,'Long responses and cutoffs during PPO training',fontsize=18,weight='bold',color=ink)
fig.text(.036,.880,'Original reward through update 350  •  2,888 rollouts  •  20% assay budget  •  No explicit length penalty',fontsize=10.7,color=grey)
for ax in [a,b]:
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelsize=9.6,colors=grey,pad=7)
    ax.set_xlim(0,350)
    ax.set_xticks(range(0,351,50))
    ax.grid(axis='y',color='#dce3ec',linewidth=.75)
    ax.set_axisbelow(True)
    ax.axvline(300,color='#9aa9bc',lw=1,ls='--')
a.set_ylim(0,4100)
a.set_yticks([0,1000,2000,3000,4000])
a.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
a.set_title('Mean generated tokens per decision',loc='left',fontsize=11.3,fontweight='bold',color=ink,pad=9)
a.plot(x,y,lw=2.25,color=teal)
a.scatter([x[-1]],[y[-1]],s=26,color=teal,clip_on=False)
a.annotate(f'{y[-1]:,.0f}',(350,y[-1]),xytext=(8,0),textcoords='offset points',ha='left',va='center',color=teal,fontsize=11,weight='bold')
b.set_ylim(0,25)
b.set_yticks([0,5,10,15,20,25])
b.yaxis.set_major_formatter(StrMethodFormatter('{x:.0f}%'))
b.set_title('Rollouts ending at the 16,384-token limit',loc='left',fontsize=11.3,fontweight='bold',color=ink,pad=9)
for z,c,label in [(total,red,'All cutoffs'),(neutral,'#7957ac','Zero advantage')]:
    b.plot(x,z,lw=2.1,color=c)
    b.scatter([350],[z[-1]],s=24,color=c,clip_on=False)
    b.annotate(f'{z[-1]:.1f}%'+chr(10)+label,(350,z[-1]),xytext=(8,0),textcoords='offset points',ha='left',va='center',color=c,fontsize=9)
b.set_xlabel('Optimizer update',fontsize=10.5,color=grey,labelpad=8)
fig.text(.035,.041,'Each point covers the previous 24 groups (192 rollouts), with three groups per target. The purple line is a subset of all cutoffs.',fontsize=9,color=grey)
fig.savefig(D/'training-lengths.png',facecolor='white')
