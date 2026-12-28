from repetition_stats import z, flag, Counter
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
steps=list(range(454,501))
cut=[];rep=[]
for s in steps:
 rows=[x for x in z if x.mode=="async32" and s-3<=x.step<=s]
 assert sorted(Counter(x.target for x in rows if x.turn==0).values())==[8]*8
 cut.append(sum(x.cut for x in rows)/64)
 rep.append(sum(x.cut and flag(x) for x in rows)/64)
assert (round(64*cut[-1]),round(64*rep[-1]))==(58,44)
ink="#142e46";gray="#486075";red="#bd411e";blue="#265982"
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'xtick.color':gray,'ytick.color':gray,'font.size':11})
fig=plt.figure(figsize=(10,5.1),dpi=170)
ax=fig.add_axes([.095,.225,.735,.54])
fig.text(.043,.92,'Repetition became common late in training',size=19,weight='bold')
fig.text(.044,.84,'Share of the last 64 training rollouts ending at the 16,384-token limit',size=12,color=gray)
ax.set(xlim=(454,500),ylim=(-.02,1),xticks=[454,460,465,470,475,480,485,490,495,500],yticks=[0,.25,.50,.75,1])
ax.yaxis.set_major_formatter(PercentFormatter(1,0))
ax.tick_params(length=0,pad=7)
for sp in ax.spines.values():sp.set_visible(False)
ax.grid(axis='y',color="#dfe6eb",lw=.9)
ax.set_axisbelow(True)
ax.axvline(475,color='#9cadbb',ls='--',lw=1.1)
ax.text(474,.86,'First cutoff with\nheavy repetition',ha='right',va='top',color=gray,size=10)
ax.text(475,.86,'  475',ha='left',va='top',color=ink,size=10,weight='bold')
for y,c,label in [(cut,blue,'All cutoffs\n58 of 64'),(rep,red,'Repetitive\ncutoffs\n44 of 64')]:
 ax.plot(steps,y,lw=2.6,color=c,clip_on=False)
 ax.plot(500,y[-1],'o',ms=6,color=c,clip_on=False)
 ax.text(501,y[-1],label,va='center',color=c,fontsize=10.5,weight='bold')
ax.set_xlabel("Optimizer update",color=gray,labelpad=9)
fig.text(.044,.041,'Heavy repetition means over half of the 16-token sequences in the last 1,024 thinking tokens were repeats.',size=9.25,color=gray)
fig.savefig('training-cutoffs.png',facecolor='white')
