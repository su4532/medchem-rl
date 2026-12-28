"""Measure update 220 and base Inkling from the original RORγ start."""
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
CONTINUATION = ROOT.parent / "rl_rorgamma_six_assay_rtg_ablation_20261210"
PARENT = ROOT.parent / "rl_rorgamma_ten_assay_20261210"
sys.path.insert(0,str(REF/"source"))

from common import observation,read
from environment import Episode,digest,save
from prepare import elite_nodes
from provider import Backend,FREE_MODEL,render
from importlib.util import module_from_spec,spec_from_file_location
trainer_spec=spec_from_file_location("continuation",CONTINUATION/"run.py")
continuation=module_from_spec(trainer_spec)
trainer_spec.loader.exec_module(continuation)

OUT = ROOT / "results"


def prepare():
    for rel, expected in read(REF/"frozen-hashes.json").items():
        assert digest(REF/rel)==expected,rel
    c=dict(read(PARENT/"results/training/plan.json")["configuration"],
           display_name="RORgamma original-start ten-assay pilot")
    assert c["model"]==FREE_MODEL
    parent_eval=PARENT/"results/training/evaluation/update-220/summary.json"
    prior=read(parent_eval)
    state=read(PARENT/"results/training/resume.json")
    assert prior["checkpoint"]==state["checkpoint"] and state["updates"]==220
    row=dict(read(REF/"private/row.json"),prefix_actions=[],total_budget=11)
    graph=read(REF/"private/environment.json")
    ep=Episode(row,graph)
    elites=elite_nodes(ep)
    assert len(elites)==16 and not set(ep.measured)&elites
    obs=observation(ep,(),c["contract"])
    assert obs["measurements_remaining"]==10 and len(obs["available_choices"])==6
    start_id=ep.to_id[row["start_id"]]
    assert not set(ep.frontier())&elites
    continuation.OUT=OUT
    backend=Backend(c,continuation.Meter(c))
    msg,prompt,_=render(backend.renderer,obs,c)
    save(OUT/"initial-prompt.json",dict(messages=msg,input_ids=prompt.to_ints()))
    witness_source=ROOT.parent/"output/rorgamma-minimum-assay-route-20261209/route.json"
    archive=read(witness_source)
    assert archive["start"]==row["start_id"]
    route=archive["legal_single_hop_assays"][:10]
    for node in route:
        ep.step(dict(action="assay",compound_id=ep.to_id[node],rationale="Verify an available assay."))
    assert ep.score()["new_elites"]==8 and ep.terminal=="budget_exhausted"
    seeds=list(range(847700000,847700016))
    plan=dict(assays=10,history="original-start",start_id=start_id,prior_elites=0,unrecovered_elites=16,
              known_legal_path_new_elites=8,witness=[ep.to_id[n] for n in route],seeds=seeds,
              witness_source_sha256=digest(witness_source),checkpoint=state["checkpoint"],
              config=c,script=digest(__file__),prior_saved_history_eval=digest(parent_eval))
    filename=OUT/"plan.json"
    if filename.exists():
        assert read(filename)==plan
    save(filename,plan)
    return backend,row,graph,plan


def episode_score(result, rows):
    scored=[(i+1,r["action"]["compound_id"]) for i,r in
            enumerate(t for t in rows if t["assay_committed"]) if r["immediate_reward"]>0]
    hits=[x[1] for x in scored]
    assert len(hits)==result["new_elites"]==len(set(hits))
    return dict(seed=result["seed"],new_elites=result["new_elites"],elite_ids=hits,elite_hit_steps=[s for s,_ in scored],
                assays=result["new_assays"],elite_recall_percent=result["elite_recall_percent"],
                termination=result["termination"])


def summary(rows):
    elites=[a["new_elites"] for a in rows]
    return dict(n=len(rows),mean_new_elites=statistics.mean(elites),
                any_elite=sum(x>0 for x in elites),at_least_two=sum(x>=2 for x in elites),at_least_three=sum(x>=3 for x in elites),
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
    backend,row,graph,plan=prepare()
    trained=await evaluate(backend,row,graph,plan,"checkpoint-220")
    base=await evaluate(backend,row,graph,plan,"base")
    assert [x["seed"] for x in trained["episodes"]]==[x["seed"] for x in base["episodes"]]==plan["seeds"]
    diffs=[b["new_elites"]-a["new_elites"] for a,b in zip(base["episodes"],trained["episodes"],strict=True)]
    save(OUT/"report.json",dict(assay_budget=10,start=plan["start_id"],base=base,checkpoint_220=trained,
        paired_deltas=diffs,delta_mean_new_elites=statistics.mean(diffs),
        win_tie_loss=[sum(d>0 for d in diffs),sum(d==0 for d in diffs),sum(d<0 for d in diffs)]))
    save(OUT/"progress.json",dict(phase="complete",updated_at=time.time()))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT/"pilot.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if "--preflight" in sys.argv:
            prepare()
        elif not (OUT/"report.json").exists():
            asyncio.run(run())
