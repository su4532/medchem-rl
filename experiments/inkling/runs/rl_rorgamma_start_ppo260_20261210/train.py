"""Resume original-start reward-to-go PPO from update 240 through update 260."""
import asyncio
import fcntl
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
PARENT=ROOT.parent/"rl_rorgamma_start_pilot_20261210"
CONFIRM=ROOT.parent/"rl_rorgamma_start_confirm48_20261210"
sys.path.insert(0,str(PARENT))
import pilot
from common import observation,read
from environment import Episode,digest,save
from provider import Backend,FREE_MODEL,render

continuation=pilot.continuation
continuation.ROOT=ROOT
continuation.OUT=OUT
continuation.EVAL_UPDATES=(260,)
continuation.MAX_GROUPS=285


class OriginalStartBackend(Backend):
    async def save_state(self, name):
        return await super().save_state("original-start-ten-assay-" + name.removeprefix("six-assay-"))


def prepare_training(assignment):
    assert assignment=="reward_to_go"
    parent=PARENT/"results/training"
    state=read(parent/"resume.json")
    origin=read(parent/"plan.json")
    assert state["updates"]==240 and origin["credit_assignment"]==assignment and origin["assays"]==10
    fresh=read(CONFIRM/"results/report.json")
    before=fresh["arms"]["checkpoint-240"]
    assert fresh["status"]=="complete" and before["version"]==state["checkpoint"] and len(before["episodes"])==48
    for rel,expected in read(pilot.REF/"frozen-hashes.json").items():
        assert digest(pilot.REF/rel)==expected,rel
    c=dict(origin["configuration"],display_name="RORgamma original-start PPO 240–260")
    assert c["model"]==FREE_MODEL
    backend=OriginalStartBackend(c,continuation.Meter(c))
    row=dict(read(pilot.REF/"private/row.json"),prefix_actions=[],total_budget=11)
    graph=read(pilot.REF/"private/environment.json")
    ep=Episode(row,graph)
    obs=observation(ep,(),c["contract"])
    msg,prompt,_=render(backend.renderer,obs,c)
    assert read(PARENT/"results/initial-prompt.json")==dict(messages=msg,input_ids=prompt.to_ints())
    assert ep.score()["elite_recovered"]==0 and obs["measurements_remaining"]==10
    plan=dict(origin_checkpoint=state["checkpoint"],origin_update=state["updates"],origin_groups=state["groups"],
        assays=10,start=ep.to_id[row["start_id"]],credit_assignment=assignment,use_case="original-start continuation",
        configuration=c,group_size=c["group_size"],update_target=260,evaluations=continuation.EVAL_UPDATES,
        eval_seeds=[x["seed"] for x in before["episodes"]],checkpoint_interval=continuation.CHECKPOINT_INTERVAL,
        training_seed_base=origin["training_seed_base"],pipeline_depth=continuation.PIPELINE_DEPTH,
        group_cap=continuation.MAX_GROUPS,config_sha256=digest(parent/"plan.json"),
        origin_eval_sha256=digest(CONFIRM/"results/report.json"),runner_sha256=digest(__file__),
        engine_sha256=digest(Path(continuation.__file__)),
        baseline=dict(mean_new_elites=before["mean_new_elites"],at_least_two=before["at_least_two"],
                      at_least_three=before["at_least_three"]))
    path=OUT/"plan.json"
    if path.exists():
        assert read(path)==json.loads(json.dumps(plan))
    save(path,plan)
    return plan,backend,row,graph,before["episodes"]


def summarize(rows):
    vals=[x["new_elites"] for x in rows]
    return dict(n=len(rows),mean_new_elites=statistics.mean(vals),
        mean_starting_recall_percent=statistics.mean(x["starting_elite_recall_percent"] for x in rows),
        mean_final_recall_percent=statistics.mean(x["elite_recall_percent"] for x in rows),
        any_elite=sum(x>0 for x in vals),at_least_two=sum(x>=2 for x in vals),at_least_three=sum(x>=3 for x in vals),
        distribution={str(k):vals.count(k) for k in range(11)})


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        continuation.prepare=prepare_training
        continuation.summarize=summarize
        if "--preflight" in sys.argv:
            prepare_training("reward_to_go")
        elif not (OUT/"report.json").exists():
            try:
                asyncio.run(continuation.run_arm("reward_to_go"))
            except BaseException as exc:
                continuation.progress("interrupted",error=type(exc).__name__,reason=str(exc))
                raise
