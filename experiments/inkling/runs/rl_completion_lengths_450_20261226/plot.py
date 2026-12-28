"""Replot the main 20% budget training run and matched held-out checkpoint evaluations."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parent
data = json.loads((root / "aggregate.json").read_text())
train = [dict(r) for r in data['groups'] if r['optimizer_update'] is not None]
held = data['heldout']
assert [r['optimizer_update'] for r in train] == list(range(1,451))
assert [r['checkpoint'] for r in held] == [0,100,200,300,400,450]
for i, row in enumerate(train,1):
    window = train[i-8:i]
    row['mean_tokens_trailing_8'] = (sum(r['output_tokens'] for r in window) /
                                     sum(r['turns'] for r in window)) if i >= 8 else None
    row['thinking_penalty_threshold'] = None if i < 351 else 12288 if i < 366 else 8192
    row['cutoff_penalty_elite_units'] = 0 if i < 351 else 0.1 if i < 366 else 0.5

def export(name, rows):
    with (root / (name + '.csv')).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
export('training-updates', train)
export('heldout-checkpoints', held)
export('heldout-by-target', data['heldout_by_target'])

ink, sub, grid = '#132C42', '#4E6577', '#DFE8EE'
teal, raw, violet, gold, red = '#00796E', '#99ADC2', '#674BC0', '#BB7613', '#C14237'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,
                     'xtick.color':sub,'ytick.color':sub,'pdf.fonttype':42,'axes.spines.top':False,
                     'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False})
fig=plt.figure(figsize=(12.6,8.55),facecolor='white')
left, right = .084,.944
ax=fig.add_axes([left,.438,right-left,.367])
ev=fig.add_axes([left,.119,right-left,.17])
fig.text(.039,.943,"Average response length over 450 PPO updates",weight='bold',fontsize=22)
fig.text(.04,.902,"Tokens per response, including reasoning and truncated outputs   ·   20% assay budget",color=sub,fontsize=12)
fig.text(.04,.842,"Training",fontsize=14.5,weight='bold')
legend=[Line2D([],[],marker='o',markersize=5,color=raw,lw=.9,label='Each update'),
        Line2D([],[],color=teal,lw=3,label='Trailing 8 updates'),
        Line2D([],[],color=gold,ls='--',lw=1.7,label='351  Penalty starts'),
        Line2D([],[],color=red,ls='--',lw=1.7,label='366  Stronger penalty')]
fig.legend(handles=legend,loc="center right",bbox_to_anchor=(.95,.85),frameon=False,
           handlelength=2.0,handletextpad=.6,columnspacing=1.7,ncol=4,fontsize=10.8)
for a in [ax,ev]:
    a.set_xlim(-1.5,452)
    a.set_axisbelow(True)
    a.grid(axis='y',color=grid,linewidth=.8)
    a.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    a.tick_params(axis='both',length=0,pad=8,labelsize=10.4)
ax.set_ylim(0,6000)
ax.set_yticks(range(0,6001,1000))
ax.set_xticks([1,50,100,150,200,250,300,350,400,450])
x=[r['optimizer_update'] for r in train]
mean=[r['mean_tokens'] for r in train]
smooth=[r['mean_tokens_trailing_8'] for r in train]
ax.plot(x,mean,color=raw,alpha=.58,lw=.78)
ax.scatter(x,mean,s=9,facecolor=raw,edgecolor='none',alpha=.88)
for u,c in [(350.5,gold),(365.5,red)]:
    ax.axvline(u,ls=(0,(4,3)),color=c,lw=1.6,alpha=.95)
ax.plot(x,smooth,lw=4.6,c='white',alpha=.85,zorder=4)
ax.plot(x,smooth,lw=2.6,c=teal,zorder=5,solid_capstyle='round')
peak = max(range(8,451),key=lambda i:smooth[i-1])
for step, offset, ha in [(8,(6,22),'left'),(peak,(-63,48),'right'),(450,(-2,-61),'right')]:
    val=smooth[step-1]
    lab=f'{val:,.0f}' if step!=peak else f'Peak  {val:,.0f} at {step}'
    ax.scatter([step],[val],s=48,facecolor=teal,edgecolor='white',linewidth=1.3,zorder=6)
    ax.annotate(lab,(step,val),offset,xycoords='data',textcoords='offset points',ha=ha,va='center',
                fontsize=11,color=teal,weight='bold',zorder=7,
                arrowprops=dict(arrowstyle='-',color=teal,shrinkA=2,shrinkB=5,lw=.85),
                bbox=dict(boxstyle='round,pad=.15',fc='white',ec='none',alpha=.95))
n=len(data['complete_targets'])
suffix=' (interim)' if n<8 else ''
fig.text(.04,.342,'Held-out checkpoints'+suffix,weight='bold',fontsize=14.5)
fig.text(.944,.344,f'Same {n} targets  ×  8 matched seeds at each checkpoint',ha='right',color=sub,fontsize=11)
ev.set_ylim(0,5600)
ev.set_yticks([0,2000,4000])
ev.set_xticks([0,100,200,300,400,450],['Base','100','200','300','400','450'])
hx=[r['checkpoint'] for r in held]
hy=[r['mean_tokens'] for r in held]
ev.plot(hx,hy,color=violet,alpha=.7,lw=1.65,ls=(0,(4,3)))
ev.scatter(hx,hy,color=violet,s=68,edgecolor='white',linewidth=1.5,zorder=4,clip_on=False)
for i,j in zip(hx,hy):
    ev.annotate(f'{j:,.0f}',(i,j),(12 if i==0 else 0,10),textcoords='offset points',ha='center',
                fontsize=11.5,weight='bold',color=violet,bbox=dict(fc='white',ec='none',pad=.4))
fig.text(.04,.037,'Every response counts once. The dashed lines mark the start of the length penalty and its increase.',fontsize=10.5,color=sub)
for ext in ('png','pdf'):
    fig.savefig(root / ('completion-length.'+ext),dpi=155,facecolor='white')
