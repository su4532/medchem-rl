"""Paired six-assay PPO continuations with reward-to-go and trajectory credit."""
import argparse
import asyncio
import fcntl
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
import time

import tinker

ROOT = Path(__file__).resolve().parent
REF = ROOT.parent / "rl_rorgamma_three_assay_dense_20261209"
PILOT = ROOT.parent / "rl_rorgamma_six_assay_pilot_20261209"
PARENT_RUN = ROOT.parent / "rl_rorgamma_six_assay_ppo100_20261209"
sys.path.insert(0, str(REF / "source"))

from common import observation, read
from credit import turn_advantages
from environment import Episode, digest, save
from native import LikelihoodMismatch, guarded_update, split_records
from provider import Backend, FREE_MODEL, render

OUT = ROOT/"results"
EVAL_UPDATES = (150,200)
ARMS = ("reward_to_go","terminal")
HISTORY = "history-1"
CHECKPOINT_INTERVAL = 5
MAX_GROUPS = 250
PIPELINE_DEPTH = 4


class Meter:
    def __init__(self, cfg):
        self.cfg = cfg
        self.path = OUT/"usage.json"
        self.usage = read(self.path) if self.path.exists() else dict(calls=0, tokens=0)

    def check(self):
        if (ROOT/"STOP").exists():
            raise RuntimeError("Stopped by request")
        if shutil.disk_usage(ROOT).free < 512 * 1024**2:
            raise RuntimeError("Insufficient local disk headroom")

    async def wait(self, future):
        return await asyncio.wait_for(future, timeout=self.cfg["operation_timeout_seconds"])

    def reserve(self, reserved):
        self.check()
        self.usage["calls"] += 1
        save(self.path, self.usage)

    def settle(self, reserved, used):
        self.usage["tokens"] += used
        save(self.path, self.usage)


def progress(phase, **fields):
    status = dict(phase=phase, time=time.time(), **fields)
    save(OUT/"progress.json", status)
    print(json.dumps(status), flush=True)


def prepare(assignment):
    source = read(REF/"frozen-hashes.json")
    for rel, expected in source.items():
        if digest(REF/rel) != expected:
            raise ValueError(f"Parent source changed: {rel}")
    origin=read(PARENT_RUN/"results/plan.json")
    parent_state=read(PARENT_RUN/"results/resume.json")
    parent_report=read(PARENT_RUN/"results/report.json")
    assert parent_report["status"]=="complete" and parent_state["updates"]==100
    assert parent_report["checkpoint"]==parent_state["checkpoint"]
    assert parent_state["groups"]==100 and origin["history"]==HISTORY
    c=dict(origin["configuration"], display_name=f"RORgamma PPO 100–200 {assignment}")
    assert c["model"]==FREE_MODEL and origin["assays"]==6
    graph=read(REF/"private/environment.json")
    history=read(REF/"private/histories.json")[HISTORY]
    row=dict(read(REF/"private/row.json"),prefix_actions=history["actions"],total_budget=len(history["actions"])+7)
    plan_pilot=read(PILOT/"results/plan.json")
    before=read(PARENT_RUN/"results/evaluation/update-100/summary.json")["episodes"]
    seeds=[x["seed"] for x in before]
    assert seeds==plan_pilot["paired_seeds"]+plan_pilot["fresh_seeds"] and len(seeds)==16
    meter=Meter(c)
    backend=Backend(c,meter)
    ep=Episode(row,graph)
    obs=observation(ep,(),c["contract"])
    messages,prompt,_=render(backend.renderer,obs,c)
    assert obs["measurements_remaining"] == 6
    assert read(PILOT/"results/prepared-prompts"/f"{HISTORY}.json")==dict(messages=messages,input_ids=prompt.to_ints())
    plan=dict(history=HISTORY, assays=6, remaining_elites=len(history["unmeasured_elites"]),
              credit_assignment=assignment, origin_checkpoint=parent_state["checkpoint"],
              origin_update=parent_state["updates"], origin_groups=parent_state["groups"],
              origin_plan_sha256=digest(PARENT_RUN/"results/plan.json"),
              origin_eval_sha256=digest(PARENT_RUN/"results/evaluation/update-100/summary.json"),
              starts_with=history["starting_elites"], group_size=c["group_size"], update_target=EVAL_UPDATES[-1],
              evaluations=EVAL_UPDATES, eval_seeds=seeds, checkpoint_interval=CHECKPOINT_INTERVAL,
              group_cap=MAX_GROUPS, pipeline_depth=PIPELINE_DEPTH, training_seed_base=origin["training_seed_base"],
              pilot_report_sha256=digest(PILOT/"results/report.json"), runner_sha256=digest(__file__),
              parent_manifest_sha256=digest(REF/"frozen-hashes.json"), configuration=c,
              baseline=dict(mean_new_elites=statistics.mean(x["new_elites"] for x in before),
                            at_least_two=sum(x["new_elites"]>=2 for x in before)))
    plan_path=OUT/"plan.json"
    if plan_path.exists() and read(plan_path) != json.loads(json.dumps(plan)):
        raise RuntimeError("Run plan changed after launch")
    save(plan_path,plan)
    return plan,backend,row,graph,before


def summarize(episodes):
    scores=[x["new_elites"] for x in episodes]
    return dict(n=len(episodes), mean_new_elites=statistics.mean(scores),
        mean_starting_recall_percent=statistics.mean(x["starting_elite_recall_percent"] for x in episodes),
        mean_final_recall_percent=statistics.mean(x["elite_recall_percent"] for x in episodes),
        at_least_two=sum(x>=2 for x in scores), distribution={str(k):scores.count(k) for k in range(7)})


async def evaluate(backend, sampler, update, checkpoint, row, graph, plan, before):
    root=OUT/"evaluation"/f"update-{update:03d}"
    summary=root/"summary.json"
    if summary.exists():
        result=read(summary)
        assert result["checkpoint"] == checkpoint
        return result
    progress("evaluating",updates=update,committed_updates=update)
    episodes=[]
    seeds=plan["eval_seeds"]
    for offset in range(0,len(seeds),plan["group_size"]):
        rows,_=await backend.batch(sampler,root/f"batch-{offset:02d}",seeds[offset:offset+plan["group_size"]],
                                   checkpoint,row,graph)
        episodes.extend(rows)
    assert [x["seed"] for x in episodes] == [x["seed"] for x in before]
    delta=[a["new_elites"]-b["new_elites"] for a,b in zip(episodes,before,strict=True)]
    multi_toward=sum(a["new_elites"]>=2>b["new_elites"] for a,b in zip(episodes,before,strict=True))
    multi_away=sum(b["new_elites"]>=2>a["new_elites"] for a,b in zip(episodes,before,strict=True))
    n=multi_toward+multi_away
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(multi_toward,multi_away)+1))/2**n)
    result=dict(updates=update,checkpoint=checkpoint,**summarize(episodes),
                delta_mean_new_elites=statistics.mean(delta), paired_new_elite_deltas=delta,
                multi_elite_flips=dict(toward=multi_toward,away=multi_away,exact_p=p),
                baseline=plan["baseline"],episodes=episodes)
    save(summary,result)
    progress("evaluated",updates=update,committed_updates=update,mean_new_elites=result["mean_new_elites"],
             at_least_two=result["at_least_two"],n=result["n"])
    return result


async def train(plan, backend, row, graph, before):
    state_path=OUT/"resume.json"
    state=read(state_path) if state_path.exists() else dict(
        checkpoint=plan["origin_checkpoint"],updates=plan["origin_update"],groups=plan["origin_groups"],milestones={})
    if not state_path.exists():
        save(state_path,state)
    progress("opening_trainer",updates=state["updates"],committed_updates=state["updates"])
    ok=False
    try:
        save(OUT/"provider-info.json",await backend.connect(state["checkpoint"]))
        checkpoint=state["checkpoint"]
        keep=set(state["milestones"].values())|{checkpoint}
        await backend.prune(keep,final=True)
        updates=state["updates"]
        sampler=None

        # A resumed session gets a distinct evidence directory. Groups after the
        # last committed checkpoint are regenerated from the restored policy.
        run_id=backend.training.model_id.replace(":","-")
        group_dir=OUT/"sessions"/run_id/"training"
        for group in range(state["groups"],MAX_GROUPS+1):
            backend.meter.check()
            if sampler is None:
                version=f"{backend.training.model_id}/update-{updates:03d}"
                sampler=backend.limit(await backend.meter.wait(backend.training.save_weights_and_get_sampling_client()))
            if updates in EVAL_UPDATES:
                assert updates == state["updates"]
                await evaluate(backend,sampler,updates,checkpoint,row,graph,plan,before)
            if updates == EVAL_UPDATES[-1] or group == MAX_GROUPS:
                break
            folder=group_dir/f"group-{group+1:03d}"
            first_seed=plan["training_seed_base"]+plan["group_size"]*group
            seeds=range(first_seed,first_seed+plan["group_size"])
            progress("sampling",updates=updates,committed_updates=state["updates"],group=group+1)
            started=time.perf_counter()
            scores, episodes=await backend.batch(sampler,folder,seeds,version,row,graph)
            sampling_seconds=time.perf_counter()-started
            advantages,credit=turn_advantages(scores,episodes,assignment=plan["credit_assignment"])
            save(folder/"credit.json",credit)
            has_signal=any(a!=0 for lane in advantages for a in lane)
            if has_signal:
                c=backend.config
                chunks=split_records(episodes,advantages,c["backward_token_budget"],c["backward_max_records"])

                async def discard(_):
                    # Retire the dirty trainer. The supervisor reloads only the
                    # last durable weights and optimizer state on a retry.
                    await backend.close(False)
                    backend.service=None

                progress("updating",updates=updates,committed_updates=state["updates"],group=group+1)
                started=time.perf_counter()
                try:
                    diagnostic,optim=await guarded_update(backend.training,chunks,c,version,discard,
                        pipeline_depth=PIPELINE_DEPTH,await_call=backend.meter.wait)
                except LikelihoodMismatch as exc:
                    save(folder/"guard-failure.json",dict(reason=str(exc),audits=exc.audits,discarded=exc.restored))
                    raise
                save(folder/"optimizer.json",optim.model_dump(mode="json"))
                save(folder/"native-ppo.json",dict(**diagnostic,training_seconds=time.perf_counter()-started))
                updates+=1
                sampler=None
            save(folder/"metrics.json",dict(group=group+1,updates=updates,signal=has_signal,
                sampling_seconds=sampling_seconds,**summarize(scores)))
            if has_signal and updates % CHECKPOINT_INTERVAL == 0:
                progress("saving_checkpoint",updates=updates,committed_updates=state["updates"],group=group+1)
                checkpoint=await backend.save_state(f"six-assay-{plan['credit_assignment']}-{updates:03d}")
                if updates in EVAL_UPDATES:
                    state["milestones"][str(updates)]=checkpoint
                state.update(checkpoint=checkpoint,updates=updates,groups=group+1)
                save(state_path,state)
                await backend.prune(set(state["milestones"].values())|{checkpoint},final=True)
            elif group+1 == MAX_GROUPS:
                # Retain a partially completed run if the group cap is reached.
                if updates != state["updates"]:
                    checkpoint=await backend.save_state(f"six-assay-{plan['credit_assignment']}-{updates:03d}")
                state.update(checkpoint=checkpoint,updates=updates,groups=group+1)
                save(state_path,state)
                await backend.prune(set(state["milestones"].values())|{checkpoint},final=True)
            progress("trained_group",updates=updates,committed_updates=state["updates"],
                     group=group+1,**summarize(scores))

        curve=[read(f) for f in sorted((OUT/"evaluation").glob("update-*/summary.json"))]
        status="complete" if updates==EVAL_UPDATES[-1] else "group_cap"
        save(OUT/"report.json",dict(status=status,updates=updates,groups=group,checkpoint=checkpoint,
            scope="Single-history overfit comparison, initialized from the same saved weights and Adam state.",
            credit_assignment=plan["credit_assignment"], origin_checkpoint=plan["origin_checkpoint"],
            baseline=plan["baseline"],evaluations=curve))
        progress(status,updates=updates,committed_updates=state["updates"],groups=group)
        ok=True
    finally:
        await backend.close(ok)


async def run_arm(assignment):
    for attempt in range(4):
        plan,backend,row,graph,before=prepare(assignment)
        try:
            await train(plan,backend,row,graph,before)
            return
        except (LikelihoodMismatch, TimeoutError, tinker.APIConnectionError, tinker.RateLimitError, tinker.InternalServerError) as exc:
            save(OUT/f"interruption-{time.time_ns()}.json",dict(attempt=attempt,error=type(exc).__name__,details=str(exc)))
            if attempt==3:
                raise
            progress("recovering",attempt=attempt+1,error=type(exc).__name__)
            await asyncio.sleep(20)


def compare():
    reports=[read(ROOT/"results"/arm/"report.json") for arm in ARMS]
    assert reports[0]["origin_checkpoint"]==reports[1]["origin_checkpoint"]
    baseline=reports[0]["baseline"]
    assert reports[1]["baseline"]==baseline
    comparisons=[]
    for a,b in zip(reports[0]["evaluations"],reports[1]["evaluations"],strict=True):
        assert a["updates"]==b["updates"]
        paired=list(zip(a["episodes"],b["episodes"],strict=True))
        assert all(u["seed"]==v["seed"] for u,v in paired)
        delta=[v["new_elites"]-u["new_elites"] for u,v in paired]
        toward=sum(v["new_elites"]>=2>u["new_elites"] for u,v in paired)
        away=sum(u["new_elites"]>=2>v["new_elites"] for u,v in paired)
        n=toward+away
        p=min(1.,2*sum(math.comb(n,k) for k in range(min(toward,away)+1))/2**n)
        comparisons.append(dict(updates=a["updates"],n=len(delta),
            reward_to_go_mean=a["mean_new_elites"],terminal_mean=b["mean_new_elites"],
            terminal_minus_rtg=statistics.mean(delta), paired_deltas=delta,
            reward_to_go_multi=a["at_least_two"],terminal_multi=b["at_least_two"],
            paired_multi_exact_p=p))
    save(ROOT/"results/comparison.json",dict(scope="One history and one training run per arm.",
             baseline_at_update_100=baseline,results=comparisons,checkpoints=[x["checkpoint"] for x in reports]))


def offline_credit_test():
    rows=[dict(environment_id="check",immediate_rewards=[1/16,0,0]),
          dict(environment_id="check",immediate_rewards=[0,0,0])]
    turns=[[dict(turn=i,assay_index=i) for i in range(3)] for _ in rows]
    rtg,_=turn_advantages(rows,turns,assignment="reward_to_go")
    terminal,_=turn_advantages(rows,turns,assignment="terminal")
    assert rtg==[[1/16,0,0],[-1/16,0,0]]
    assert terminal==[[1/16]*3,[-1/16]*3]


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    args=parser.parse_args()
    base=ROOT/"results"
    base.mkdir(exist_ok=True)
    offline_credit_test()
    with (base/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for arm in ARMS:
            OUT=base/arm
            OUT.mkdir(exist_ok=True)
            if args.preflight:
                prepare(arm)
                continue
            report=OUT/"report.json"
            save(base/"active-arm.json",dict(assignment=arm))
            if not report.exists():
                try:
                    asyncio.run(run_arm(arm))
                except BaseException as exc:
                    progress("interrupted",error=type(exc).__name__,reason=str(exc))
                    raise
            if read(report)["status"]!="complete":
                raise RuntimeError(f"Arm ended early: {arm}")
        if not args.preflight:
            compare()
            save(base/"active-arm.json",dict(assignment=None,status="complete"))


if __name__ == "__main__":
    main()
