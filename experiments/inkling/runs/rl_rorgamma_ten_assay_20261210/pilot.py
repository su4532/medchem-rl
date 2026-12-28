"""Measure the update-200 policy and base Inkling with ten assays."""
import asyncio
import fcntl
import json
from pathlib import Path
import statistics
import sys
import time

import tinker

ROOT = Path(__file__).resolve().parent
REF = ROOT.parent / "rl_rorgamma_three_assay_dense_20261209"
PARENT = ROOT.parent / "rl_rorgamma_six_assay_rtg_ablation_20261210"
sys.path.insert(0,str(REF/"source"))

from common import observation,read
from environment import Episode,digest,parse,save
from prepare import elite_nodes
from provider import Backend,FREE_MODEL,render
sys.path.insert(1,str(PARENT))
import run as continuation

OUT = ROOT / "results"


def prepare():
    for rel, expected in read(REF/"frozen-hashes.json").items():
        assert digest(REF/rel)==expected,rel
    c=dict(read(PARENT/"results/reward_to_go/plan.json")["configuration"],
           display_name="RORgamma ten-assay budget pilot")
    assert c["model"]==FREE_MODEL
    six=read(PARENT/"results/reward_to_go/evaluation/update-200/summary.json")
    state=read(PARENT/"results/reward_to_go/resume.json")
    assert six["checkpoint"]==state["checkpoint"] and state["updates"]==200
    history=read(REF/"private/histories.json")["history-1"]
    row=dict(read(REF/"private/row.json"), prefix_actions=history["actions"],total_budget=len(history["actions"])+11)
    graph=read(REF/"private/environment.json")
    ep=Episode(row,graph)
    elites=elite_nodes(ep)
    assert len(elites)==16 and len(set(ep.measured)&elites)==4
    obs=observation(ep,(),c["contract"])
    assert obs["measurements_remaining"]==10 and len(obs["available_choices"])==history["frontier"]
    continuation.OUT=OUT
    backend=Backend(c,continuation.Meter(c))
    msg,prompt,_=render(backend.renderer,obs,c)
    save(OUT/"initial-prompt.json",dict(messages=msg,input_ids=prompt.to_ints()))
    folder=ROOT.parent/"rl_rorgamma_late_prefix_sft_20261209/results/perfect-route-two-stage"
    confirmation,=folder.rglob("fresh-confirmation")
    source=confirmation/"original-second"
    path=[]
    actions=[]
    archived=read(source/"summary.json")["measured"]
    for item in archived[:len(history["actions"])+10]:
        file=source/f"assay-{item['assay']:02d}"/f"attempt-{item['attempt']}"/f"{item['seed']}.json"
        action=parse(read(file)["text"])
        actions.append(action)
        path.append(dict(file=str(file.relative_to(ROOT.parent)),sha256=digest(file)))
    assert actions[:len(history["actions"])]==history["actions"]
    for action in actions[len(history["actions"]):]:
        ep.step(action)
    assert ep.score()["new_elites"]==8 and ep.terminal=="budget_exhausted"
    seeds=[x["seed"] for x in six["episodes"]]
    plan=dict(assays=10,history="history-1",prior_elites=4,unrecovered_elites=12,
              known_legal_path_new_elites=8, witness=path, seeds=seeds, checkpoint=state["checkpoint"],
              config=c, script=digest(__file__), frozen_six_assay_eval=digest(PARENT/"results/reward_to_go/evaluation/update-200/summary.json"))
    filename=OUT/"plan.json"
    if filename.exists():
        assert read(filename)==plan
    save(filename,plan)
    return backend, row, graph, plan, six


def episode_score(result, rows):
    hits=[r["action"]["compound_id"] for r in rows if r["assay_committed"] and r["immediate_reward"]>0]
    assert len(hits)==result["new_elites"]==len(set(hits))
    return dict(seed=result["seed"],new_elites=result["new_elites"],elite_ids=hits,
                assays=result["new_assays"],elite_recall_percent=result["elite_recall_percent"],
                termination=result["termination"])


def summary(rows):
    elites=[a["new_elites"] for a in rows]
    return dict(n=len(rows),mean_new_elites=statistics.mean(elites),
                at_least_two=sum(x>=2 for x in elites),at_least_three=sum(x>=3 for x in elites),
                new_elite_counts={str(k):elites.count(k) for k in range(11) if k in elites},
                any_outside_pair=sum(bool(set(a["elite_ids"])-{60,68}) for a in rows),
                elite_ids=sorted({x for a in rows for x in a["elite_ids"]}),
                mean_assays=statistics.mean(a["assays"] for a in rows),
                mean_recall_percent=statistics.mean(a["elite_recall_percent"] for a in rows),
                terminations={k:sum(a["termination"]==k for a in rows) for k in sorted({a["termination"] for a in rows})})


async def evaluate(backend, row, graph, plan, arm):
    path=OUT/arm
    result=path/"summary.json"
    if result.exists():
        return read(result)
    c=backend.config
    service=tinker.ServiceClient(display_name=c["display_name"]+" "+arm)
    status="errored"
    version=FREE_MODEL if arm=="base" else plan["checkpoint"]
    try:
        if arm=="base":
            sampler=await backend.meter.wait(service.create_sampling_client(base_model=FREE_MODEL))
        else:
            trainer=await backend.meter.wait(service.create_training_client_from_state(version))
            assert trainer.get_info().model_data.model_name==FREE_MODEL
            sampler=await backend.meter.wait(trainer.save_weights_and_get_sampling_client())
        sampler=backend.limit(sampler)
        episodes=[]
        size=c["group_size"]
        for start in range(0,len(plan["seeds"]),size):
            save(OUT/"progress.json",dict(arm=arm,phase="sampling",completed=len(episodes),updated_at=time.time()))
            scores,raw=await backend.batch(sampler,path/f"batch-{start:02d}",plan["seeds"][start:start+size],version,row,graph)
            episodes.extend(episode_score(score,rows) for score,rows in zip(scores,raw,strict=True))
        value=dict(version=version,**summary(episodes),episodes=episodes)
        save(result,value)
        print(arm,{k:v for k,v in value.items() if k not in ("episodes","version")},flush=True)
        status="success"
        return value
    finally:
        await asyncio.wait_for(service.close(status),timeout=30)


async def run():
    backend,row,graph,plan,six=prepare()
    trained=await evaluate(backend,row,graph,plan,"checkpoint-200")
    base=await evaluate(backend,row,graph,plan,"base")
    assert [x["seed"] for x in trained["episodes"]]==[x["seed"] for x in base["episodes"]]==plan["seeds"]
    save(OUT/"report.json",dict(assay_budget=10,base=base,checkpoint_200=trained,
                               same_checkpoint_six_assay=dict(mean_new_elites=six["mean_new_elites"],at_least_three=0,n=len(plan["seeds"]))))
    save(OUT/"progress.json",dict(phase="complete",updated_at=time.time()))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT/"pilot.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if "--preflight" in sys.argv:
            prepare()
        elif not (OUT/"report.json").exists():
            asyncio.run(run())
