"""Plot checkpoint evaluations; run with a Python environment containing matplotlib."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
data=json.loads((ROOT/'analysis.json').read_text())['evaluations']
x=np.array([r['updates'] for r in data])
fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True,layout='constrained')
for ax,key,ci,label,color,scale in [
    (axes[0],'mean_pactivity_gain','mean_gain_95_ci','Mean pActivity gain\nfrom starting compound','#235c93',1),
    (axes[1],'elite_recovery_rate','elite_rate_wilson_95_ci','Elite recovery (%)','#9d3c32',100)]:
    y=np.array([r[key]*scale for r in data]);bounds=np.array([r[ci] for r in data])*scale
    ax.errorbar(x,y,yerr=np.maximum(0,np.vstack([y-bounds[:,0],bounds[:,1]-y])),fmt='o-',capsize=4,
                color=color,lw=2,markersize=6)
    ax.axhline(y[0],color='#777777',lw=1,linestyle='--',alpha=.6)
    ax.set_ylabel(label,fontsize=11);ax.grid(axis='y',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
axes[0].set_ylim(0,max(3,max(r['mean_gain_95_ci'][1] for r in data)*1.1))
axes[1].set_ylim(-2,102);axes[1].set_xticks([0,5,20,50,100]);axes[1].set_xlim(-3,104)
axes[1].set_xlabel('Total optimizer updates',fontsize=11)
for r,xx in zip(data,x):
    axes[1].annotate(f"{r['elite_hits']}/64",(xx,r['elite_recovery_rate']*100),xytext=(0,11),
                     textcoords='offset points',ha='center',fontsize=9)
fig.suptitle('Inkling 2 Mini RL — ROR-gamma learning curve',fontsize=15,fontweight='bold')
fig.supxlabel('64 paired evaluation seeds per checkpoint · same training environment/start\n'
              'Error bars: 95% bootstrap intervals for mean gain; Wilson intervals for elite recovery',fontsize=9)
fig.savefig(ROOT/'learning-curve.png',dpi=180)
fig.savefig(ROOT/'learning-curve.svg')
plt.close(fig)
