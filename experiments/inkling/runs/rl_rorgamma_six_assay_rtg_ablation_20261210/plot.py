"""Render loss and matched scores for the two six-assay PPO continuations."""
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import statistics

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

RESULTS=Path(__file__).resolve().parent/"results"
COMPARISON=json.loads((RESULTS/"comparison.json").read_text())
ARMS = (
    ("reward_to_go", "Reward-to-go", "#24468F", "reward_to_go_mean"),
    ("terminal", "Trajectory reward", "#9A3656", "terminal_mean"),
)


def load_losses(folder):
    rows={}
    for log in sorted(folder.glob("sessions/*/training/group-*/native-ppo.json"), key=lambda p:p.stat().st_mtime_ns):
        gradient=json.loads(log.read_text())
        group=json.loads((log.parent/"metrics.json").read_text())
        rows[group["updates"]]=gradient["loss_sum"]
    if sorted(rows)!=list(range(101,201)):
        raise ValueError("Expected one valid loss value for each committed update")
    return tuple(map(list,zip(*sorted(rows.items()),strict=True)))


def rolling(values,window=10):
    return [statistics.mean(values[i-window+1:i+1]) for i in range(window-1,len(values))]


fig,(loss,score)=plt.subplots(2,1,figsize=(9.3,7.2),sharex=True)
fig.subplots_adjust(left=.12,right=.88,top=.82,bottom=.14,hspace=.55)
fig.text(.12,.95,"RORγ six-assay PPO continuation",fontsize=20,fontweight="bold",color="#18283A")
fig.text(.12,.91,"Same update-100 checkpoint · 100 further updates per arm · One assay history",
         fontsize=10.5,color="#526477")
for ax in (loss,score):
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["bottom","left"]].set_color("#CFD8E3")
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#E5EAF1",linewidth=.8)
    ax.tick_params(axis="both",labelcolor="#526477",color="#AAB8CB")
    ax.set_xlim(97.5,202.5)
    ax.xaxis.set_major_locator(MultipleLocator(25))
loss.axhline(0,color="#929FB2",linestyle=(0,(3,3)),linewidth=.9)
for folder,label,color,key in ARMS:
    x,y=load_losses(RESULTS/folder)
    loss.plot(x,y,linewidth=.95,color=color,alpha=.28)
    loss.plot(x[9:],rolling(y),linewidth=2.1,color=color,label=label)
    points=COMPARISON["results"]
    steps=[100]+[a["updates"] for a in points]
    values=[COMPARISON["baseline_at_update_100"]["mean_new_elites"]]+[a[key] for a in points]
    score.plot(steps,values,color=color,label=label,marker="o",markersize=6,
               markeredgecolor="white",linewidth=1.8)
    for i,(step,value) in enumerate(zip(steps,values,strict=True)):
        if i==0 and folder!="reward_to_go":
            continue
        offset=(6,-16) if i==0 else (-4,9 if folder=="reward_to_go" else -17)
        text=str(Decimal(str(value)).quantize(Decimal(".01"),rounding=ROUND_HALF_UP))
        score.annotate(text,(step,value),xytext=offset,textcoords="offset points",ha="center",
                       fontsize=9.5,fontweight="bold",color=color)
loss.set_title("Native PPO loss",loc="left",fontsize=13,fontweight="bold",pad=8)
loss.set_ylabel("Recorded loss")
loss.text(.995,.94,"Thin lines show individual updates",transform=loss.transAxes,
          ha="right",va="top",fontsize=8.8,color="#526477")
loss.legend(title="10-update moving average",loc="lower left",frameon=False,
            fontsize=8.8,title_fontsize=9,ncols=2)
score.set_title("Elite recovery on 16 matched seeds",loc="left",fontsize=13,fontweight="bold",pad=8)
score.set_xlabel("Optimizer update")
score.set_ylabel("Mean new elites per rollout")
score.set_ylim(0,2.65)
score.yaxis.set_major_locator(MultipleLocator(.5))
score.legend(loc="lower left",frameon=False,fontsize=8.8,ncols=2)
recall=score.secondary_yaxis("right",functions=(lambda e:25+6.25*e,lambda p:(p-25)/6.25))
recall.set_ylabel("Full-pool elite recall")
recall.set_yticks([25,30,35,40],labels=["25%","30%","35%","40%"])
recall.spines["right"].set_visible(False)
recall.tick_params(labelcolor="#526477",color="#AAB8CB")
fig.text(.12,.037,"Each rollout had six new assays. Four of 16 elites were measured in the supplied history.",
         fontsize=9,color="#526477")
fig.savefig(RESULTS/"loss-and-score.png",dpi=180,facecolor="white")
