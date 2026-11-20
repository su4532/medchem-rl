"""Standalone scientific figure from archived trajectory-divergence results."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent / 'trajectory-divergence-20261116'
T = json.loads((ROOT/'trajectories.json').read_text())
R = json.loads((ROOT/'report.json').read_text())
BLUE, ORANGE, PURPLE, TEAL = '#2463A6', '#D96B27', '#7D4CA0', '#16796E'
INK, MUTED, GRID = '#182638', '#526174', '#E5EAF0'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':INK,
    'text.color':INK,'xtick.color':MUTED,'ytick.color':MUTED,'axes.edgecolor':GRID,
    'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})


def eligible(k):
    result=[]
    for eid,t in T.items():
        seqs=[t[a]['rows'][1:] for a in ['astra-high','luna-high-corrections','astra-high-repeat2']]
        if min(map(len,seqs))>=k:
            a,b,c=[{x['id'] for x in s[:k]} for s in seqs]
            result.append(dict(environment=eid,cross=len(a&b)/k,repeat=len(a&c)/k))
    return result


def title(ax, letter, heading, subtitle):
    ax.text(0,1.12,f'{letter}  {heading}',transform=ax.transAxes,fontsize=13,fontweight='bold')
    ax.text(0,1.045,subtitle,transform=ax.transAxes,fontsize=9.5,color=MUTED)


fig=plt.figure(figsize=(15,10),facecolor='white')
gs=fig.add_gridspec(2,2,left=.075,right=.965,bottom=.11,top=.81,hspace=.56,wspace=.31,
                    height_ratios=[1,1])
fig.text(.075,.955,'Different selections, similar final potency',fontsize=25,fontweight='bold')
fig.text(.075,.914,'Astra high vs Luna high · 26 matched completed episodes · no reference ligands',
         fontsize=12,color=MUTED)
fig.text(.075,.881,'Luna includes invalid-action corrections. Astra repeat 2 provides a control for variation within one model.',
         fontsize=10,color=MUTED)

ax=fig.add_subplot(gs[0,0]); vals=eligible(10)
title(ax,'A','Different models split much earlier',f'First 10 assays · identical subset of {len(vals)} environments')
offsets=np.linspace(-.075,.075,len(vals))
for offset,row in zip(offsets,vals):
    ax.plot([offset,1+offset],[100*row['cross'],100*row['repeat']],color='#B7C1CE',lw=.8,alpha=.6,zorder=1)
    ax.scatter(offset,100*row['cross'],s=27,color=PURPLE,alpha=.72,zorder=2)
    ax.scatter(1+offset,100*row['repeat'],s=27,color=TEAL,alpha=.72,zorder=2)
means=[np.mean([x[k] for x in vals])*100 for k in ['cross','repeat']]
for i,(mean,color) in enumerate(zip(means,[PURPLE,TEAL])):
    ax.plot([i-.15,i+.15],[mean,mean],color=color,lw=3.5,zorder=3)
    ax.text(i+.18,mean,f'{mean:.0f}%',color=color,fontsize=14,fontweight='bold',va='center')
ax.set(xlim=(-.35,1.42),ylim=(-4,104),ylabel='Shared tested compounds (%)',
       xticks=[0,1],xticklabels=['Astra vs Luna','Astra run 1 vs run 2'])
ax.set_yticks([0,25,50,75,100]);ax.grid(axis='y',color=GRID,zorder=0)
ax.text(0,-.22,'Dots are environments; thick lines are means.',transform=ax.transAxes,fontsize=8.5,color=MUTED)

ax=fig.add_subplot(gs[0,1])
title(ax,'B','Final potency often converges','All 26 matched episodes · improvement from the same starting compound')
x=np.array([t['astra-high']['metrics']['improvement'] for t in T.values()])
y=np.array([t['luna-high-corrections']['metrics']['improvement'] for t in T.values()])
maximum=math.ceil(max(x.max(),y.max())*2)/2+.2
xx=np.linspace(0,maximum,200);delta=math.log10(3)
ax.fill_between(xx,xx-delta,xx+delta,color='#EBF0F7',label='Within threefold potency')
ax.plot(xx,xx,color='#95A0AE',lw=1)
ax.scatter(x,y,s=42,color=PURPLE,alpha=.8,edgecolors='white',linewidth=.6,zorder=3)
ax.set(xlim=(0,maximum),ylim=(0,maximum),xlabel='Astra high: pActivity gain',ylabel='Luna high: pActivity gain')
ax.grid(color=GRID,alpha=.6,zorder=0)
ax.text(.045,.94,'25/26 within threefold',transform=ax.transAxes,fontsize=12,fontweight='bold',va='top')
ax.text(.045,.845,'14/26 have exactly the same final pActivity',transform=ax.transAxes,fontsize=9,color=MUTED)
lipase=next(t for e,t in T.items() if e.endswith('def33cb52f24'))
lx,ly=[lipase[a]['metrics']['improvement'] for a in ['astra-high','luna-high-corrections']]
ax.annotate('Lipase episode:\nAstra stops early',xy=(lx,ly),xytext=(.3,3.0),fontsize=8.5,
            arrowprops=dict(arrowstyle='-',color=MUTED,lw=.8),color=MUTED)
ax.text(.96,.08,'Shaded band: within threefold',transform=ax.transAxes,ha='right',fontsize=8.5,color=MUTED)

eid='bindingdb_patents_14b3d1aef11e2dac__b0ef757cd1fa'
ttk=T[eid]; a=ttk['astra-high'];b=ttk['luna-high-corrections']
ax=fig.add_subplot(gs[1,0]);ax.set_axis_off()
title(ax,'C','TTK example: distinct early choices','First 10 paid assays · numbers are environment-local compound IDs')
seqs=[a['rows'][1:11],b['rows'][1:11]]
common={r['id'] for r in seqs[0]} & {r['id'] for r in seqs[1]}
for n in range(10):
    ax.text(.19+n*.079,.89,str(n+1),transform=ax.transAxes,fontsize=9,color=MUTED,ha='center')
for row,(seq,label,color) in enumerate(zip(seqs,['Astra high','Luna high'],[BLUE,ORANGE])):
    yy=.70-row*.23
    ax.text(0,yy+.04,label,transform=ax.transAxes,color=color,fontweight='bold',fontsize=10,va='center')
    for j,record in enumerate(seq):
        cx=.19+j*.079; shared=record['id'] in common
        box=FancyBboxPatch((cx-.032,yy),.064,.085,boxstyle='round,pad=0.005,rounding_size=0.01',
            transform=ax.transAxes,facecolor=PURPLE if shared else ('#E9F1FA' if row==0 else '#FBEEE5'),
            edgecolor=PURPLE if shared else color,linewidth=.8)
        ax.add_patch(box)
        ax.text(cx,yy+.042,str(record['id']),transform=ax.transAxes,ha='center',va='center',
                color='white' if shared else INK,fontsize=10,fontweight='bold' if shared else 'normal')
ax.text(.16,.31,'Only compound 77 is shared among their first ten.',transform=ax.transAxes,
        color=PURPLE,fontsize=10,fontweight='bold')
ax.text(0,.18,'Astra rationale themes: alkoxy size → branched ethers / oxetanes',transform=ax.transAxes,
        fontsize=9.2,color=BLUE)
ax.text(0,.075,'Luna rationale themes: cyclic amines → morpholine / spiro ethers',transform=ax.transAxes,
        fontsize=9.2,color=ORANGE)

ax=fig.add_subplot(gs[1,1])
title(ax,'D','Both routes find compound 74','TTK best exact pActivity observed · higher is better')
for ep,label,color in [(a,'Astra high',BLUE),(b,'Luna high',ORANGE)]:
    xs=[r['assay'] for r in ep['rows']];ys=[r['best_so_far'] for r in ep['rows']]
    ax.step(xs,ys,where='post',color=color,lw=2.4,label=label)
    ax.scatter([xs[-1]],[ys[-1]],marker='s',s=50,color=color,zorder=5)
    best=next(r for r in ep['rows'] if r['id']==74)
    ax.scatter(best['assay'],best['p_activity'],s=60,color=color,edgecolors='white',linewidth=.8,zorder=6)
ax.annotate('74 at assay 16',xy=(16,9),xytext=(9,9.19),fontsize=9,color=ORANGE,
            arrowprops=dict(arrowstyle='-',color=ORANGE,lw=.8))
ax.annotate('74 at assay 25',xy=(25,9),xytext=(25,9.19),fontsize=9,color=BLUE,
            arrowprops=dict(arrowstyle='-',color=BLUE,lw=.8))
ax.annotate('STOP: 26 assays',xy=(26,9),xytext=(24,8.50),fontsize=9,color=BLUE,
            arrowprops=dict(arrowstyle='-',color=BLUE,lw=.8))
ax.annotate('STOP: 41 assays',xy=(41,9),xytext=(31,8.12),fontsize=9,color=ORANGE,
            arrowprops=dict(arrowstyle='-',color=ORANGE,lw=.8))
ax.set(xlim=(0,44),ylim=(6.65,9.36),xlabel='Paid assays',ylabel='Best exact pActivity')
ax.grid(color=GRID,alpha=.8);ax.legend(frameon=False,loc='lower right',fontsize=9)

fig.text(.075,.047,'Overlap excludes the free starting compound. Only pairs reaching each assay count enter that comparison.',fontsize=9,color=MUTED)
fig.text(.075,.026,'Rationales are prospective model explanations, not verified binding mechanisms. Curves end at each model’s actual stopping point.',fontsize=9,color=MUTED)
for extension in ['png','svg','pdf']:
    fig.savefig(ROOT/f'trajectory-divergence.{extension}',dpi=190,facecolor='white')
plt.close(fig)
paired={str(k):dict(n=len(v:=eligible(k)),mean_cross=sum(x['cross'] for x in v)/len(v),
    mean_repeat=sum(x['repeat'] for x in v)/len(v),
    cross_lower_than_repeat=sum(x['cross']<x['repeat'] for x in v),rows=v) for k in (10,20)}
(ROOT/'matched-budget-comparisons.json').write_text(json.dumps(paired,indent=2)+'\n')
print(ROOT/'trajectory-divergence.png')
