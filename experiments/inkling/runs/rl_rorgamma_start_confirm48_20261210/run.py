"""Fresh matched RORγ rollouts from the original start at a fixed ten-assay budget."""
import asyncio
from collections import Counter
import fcntl
import math
from pathlib import Path
import random
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
PILOT=ROOT.parent/"rl_rorgamma_start_pilot_20261210"
sys.path.insert(0,str(PILOT))
import pilot
from common import observation,read
from environment import Episode,digest,save
from provider import Backend,FREE_MODEL,render

SEEDS=list(range(847720000,847720048))
ARMS=("checkpoint-240","checkpoint-220","base")


def prepare():
    parent_results=PILOT/"results"
    source=read(parent_results/"plan.json")
    train=read(parent_results/"training/report.json")
    latest=read(parent_results/"training/resume.json")
    assert source["assays"]==10 and train["status"]=="complete" and latest["updates"]==240
    assert train["checkpoint"]==latest["checkpoint"]
    for rel,expected in read(pilot.REF/"frozen-hashes.json").items():
        assert digest(pilot.REF/rel)==expected,rel
    archived=read(parent_results/"report.json")
    assert not set(SEEDS)&{r["seed"] for r in archived["base"]["episodes"]}
    c=dict(source["config"],display_name="RORgamma original-start independent 48-seed evaluation")
    assert c["model"]==FREE_MODEL
    row=dict(read(pilot.REF/"private/row.json"),prefix_actions=[],total_budget=11)
    graph=read(pilot.REF/"private/environment.json")
    pilot.OUT=OUT
    pilot.continuation.OUT=OUT
    backend=Backend(c,pilot.continuation.Meter(c))
    ep=Episode(row,graph)
    obs=observation(ep,(),c["contract"])
    assert ep.to_id[row["start_id"]]==source["start_id"]==277 and obs["measurements_remaining"]==10
    assert ep.score()["new_elites"]==ep.score()["elite_recovered"]==0
    msgs, prompt,_=render(backend.renderer,obs,c)
    exact_initial=read(parent_results/"initial-prompt.json")
    assert exact_initial==dict(messages=msgs,input_ids=prompt.to_ints())
    versions={"checkpoint-240":train["checkpoint"],"checkpoint-220":source["checkpoint"],"base":FREE_MODEL}
    plan=dict(seeds=SEEDS,assays=10,start=277,arms=versions,config=c,
              archived_prompt_sha256=digest(parent_results/"initial-prompt.json"),
              parent_plan_sha256=digest(parent_results/"plan.json"),
              parent_training_sha256=digest(parent_results/"training/report.json"),
              evaluator_sha256=digest(PILOT/"pilot.py"),runner_sha256=digest(__file__),
              primary_comparison="checkpoint-240 minus checkpoint-220 in new elites per rollout")
    path=OUT/"plan.json"
    if path.exists():
        assert read(path)==plan
    save(path,plan)
    return backend,row,graph,plan


def signed_randomization(deltas):
    # Exact paired sign-flip distribution for integer differences.
    counts=Counter({0:1})
    for value in deltas:
        if value:
            updated=Counter()
            for total,multiplicity in counts.items():
                updated[total+value]+=multiplicity
                updated[total-value]+=multiplicity
            counts=updated
    cut=abs(sum(deltas))
    return sum(n for total,n in counts.items() if abs(total)>=cut)/sum(counts.values())


def compare(higher,lower):
    assert [r["seed"] for r in higher]==[r["seed"] for r in lower]==SEEDS
    differences=[a["new_elites"]-b["new_elites"] for a,b in zip(higher,lower,strict=True)]
    rng=random.Random(84772150)
    boot=sorted(statistics.mean(rng.choices(differences,k=len(differences))) for _ in range(12000))
    toward=sum(a["new_elites"]>0==b["new_elites"] for a,b in zip(higher,lower,strict=True))
    away=sum(b["new_elites"]>0==a["new_elites"] for a,b in zip(higher,lower,strict=True))
    n=toward+away
    p_hit=min(1.,2*sum(math.comb(n,k) for k in range(min(toward,away)+1))/2**n)
    return dict(n=len(SEEDS),mean_new_elites_delta=statistics.mean(differences),
                elite_recall_delta_pp=statistics.mean(differences)*100/16,
                paired_bootstrap_95_ci_new_elites=[boot[299],boot[11699]],
                paired_count_exact_p=signed_randomization(differences),
                rollouts_win_tie_loss=[sum(x>0 for x in differences),sum(x==0 for x in differences),sum(x<0 for x in differences)],
                any_hit_flips=dict(toward=toward,away=away,paired_exact_p=p_hit),seed_deltas=differences)


async def run():
    backend,row,graph,plan=prepare()
    outputs={}
    for label in ARMS:
        arm_plan=dict(plan,checkpoint=plan["arms"][label])
        value=await pilot.evaluate(backend,row,graph,arm_plan,label)
        assert value["version"]==plan["arms"][label]
        assert [x["seed"] for x in value["episodes"]]==SEEDS
        outputs[label]=value
    comparisons={}
    for a,b in [("checkpoint-240","checkpoint-220"),("checkpoint-240","base"),("checkpoint-220","base")]:
        comparisons[f"{a}_minus_{b}"]=compare(outputs[a]["episodes"],outputs[b]["episodes"])
    save(OUT/"report.json",dict(status="complete",assays=10,start=277,started_with_elites=0,arms=outputs,
          comparisons=comparisons,primary=plan["primary_comparison"],
          scope="48 fresh seed pairs on one fixed graph and one start. Base contrasts are secondary."))
    save(OUT/"progress.json",dict(phase="complete",updated_at=time.time()))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if "--preflight" in sys.argv:
            prepare()
        elif not (OUT/"report.json").exists():
            asyncio.run(run())
