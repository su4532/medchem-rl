"""Fresh Inkling PPO over heterogeneous canonical human-target assay pools."""
import asyncio
from collections import Counter
import fcntl
import gzip
from importlib.metadata import version
import itertools
import json
from pathlib import Path
from statistics import mean, pstdev
import sys
import time

import tinker

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
OUT = ROOT / "results"
sys.path.insert(0, str(WORK / "rl_cross_target_budgets_20261211"))
import train10 as parent
import provider

read, save, digest = parent.read, parent.save, parent.digest
BASE = parent.FREE_MODEL
ORIGINAL_OBSERVATION = provider.observation


def status(phase, **details):
    record = dict(phase=phase, at=time.time(), **details)
    save(OUT / "progress.json", record)
    print(json.dumps(record), flush=True)


def observe(ep, feedback, contract):
    obs = ORIGINAL_OBSERVATION(ep, feedback, contract)
    obs["response_token_limit"] = 16384
    return obs


def prepare():
    panel = read(ROOT / "panel-plan.json")
    for rel, expected in panel["source_hashes"].items():
        assert digest(parent.REF / rel) == expected, rel
    assert digest(parent.__file__) == panel["trainer_source_sha256"]
    assert digest(WORK / "rl_rorgamma_six_assay_rtg_ablation_20261210/run.py") == panel["engine_source_sha256"]
    runtime = {name: version(name) for name in panel["runtime"]}
    assert all(runtime[name].split("+")[0] == expected for name, expected in panel["runtime"].items())
    parent.engine.ROOT = ROOT
    parent.engine.OUT = OUT
    provider.observation = observe
    config = panel["config"]
    assert config["model"] == BASE and config["auxiliary_progress_weight"] == 0
    backend = parent.Backend(config, parent.engine.Meter(config))
    cases = {}
    prompt_hashes = {}
    ligands = {"candidate":set(),"heldout":set()}
    proteins = {"candidate":set(),"heldout":set()}
    for label, item in panel["cases"].items():
        folder = ROOT / "panel" / label
        inp, data = folder / "canonical-row.json", folder / "graph.json.gz"
        assert digest(inp) == item["input_sha256"] and digest(data) == item["graph_sha256"]
        row = dict(read(inp), prefix_actions=[], budget_percent=20,
                   total_budget=item["total_budget"], additional_budget=item["new_assays"])
        graph = json.loads(gzip.decompress(data.read_bytes()))
        assert row["environment_id"] == graph["environment_id"] == item["environment_id"]
        assert row["total_budget"] == len(graph["nodes"]) * 20 // 100
        ep = parent.Episode(row, graph)
        obs = observe(ep, (), config["contract"])
        assert obs["measurements_used"] == 1 and obs["measurements_remaining"] == item["new_assays"]
        assert not obs["prior_decisions"]
        assert not {"source", "background_activity", "context_limitation"} & obs["assay_context"].keys()
        assert all(set(choice)=={"compound_id","smiles"} for choice in obs["available_choices"])
        messages, prompt, _ = parent.render(backend.renderer, obs, config)
        ipath = OUT / "initial-prompts" / f"{label}.json"
        value = dict(messages=messages, token_ids=prompt.to_ints())
        if ipath.exists(): assert read(ipath) == value
        else: save(ipath, value)
        prompt_hashes[label] = digest(ipath)
        for a in item["witness_assays"]:
            ep.step(dict(action="assay",compound_id=a,rationale="Verify a legal assay."))
        assert ep.score()["elite_recall_percent"] == 100
        ligands[item["split"]].update(n["smiles"] for n in graph["nodes"])
        proteins[item["split"]].update(item["protein_sequence_sha256"])
        cases[label]=(row,graph)
    assert not ligands["candidate"] & ligands["heldout"] and not proteins["candidate"] & proteins["heldout"]
    runtime_plan = dict(panel_plan_sha256=digest(ROOT/"panel-plan.json"),runner_sha256=digest(__file__),
                        runtime=runtime,initial_prompt_sha256=prompt_hashes,execution_host="training-host")
    path=OUT/"runtime-plan.json"
    if path.exists(): assert read(path)==runtime_plan
    else:save(path,runtime_plan)
    return backend,cases,panel


def score_summary(scores, traces):
    out=parent.metrics(scores)
    out["mean_new_assays"]=mean(s["new_assays"] for s in scores)
    out["mean_tokens_per_completion"]=mean(len(r["output_ids"]) for lane in traces for r in lane)
    out["invalid_actions"]=sum(not r["assay_committed"] for lane in traces for r in lane)
    out["missing_reasoning"]=sum(not any(m.get("reasoning_content") for m in r.get("parsed_messages",[]))
                                 for lane in traces for r in lane)
    return out


async def collect(backend, sampler, cases, panel, label, stage, policy, seeds):
    folder=OUT/"evaluation"/stage/label
    summary=folder/"summary.json"
    if summary.exists():
        value=read(summary)
        assert value["policy"]==policy and [x["seed"] for x in value["episodes"]]==list(seeds)
        return value
    status("evaluating" if stage!="screen" else "screening",stage=stage,target=label,rollouts=len(seeds))
    row,graph=cases[label]
    scores,traces=await backend.batch(sampler,folder,seeds,policy,row,graph)
    value=dict(policy=policy,episodes=scores,**score_summary(scores,traces))
    if stage=="screen":
        advantages,_=parent.turn_advantages(scores,traces,assignment="reward_to_go")
        counts=[s["new_elites"] for s in scores]
        value.update(elite_counts=counts,normalized_count_sd=pstdev(counts)/panel["cases"][label]["elite_count"],
                     fraction_nonzero_advantages=mean(a!=0 for lane in advantages for a in lane),
                     full_budget=all(s["termination"]=="budget_exhausted" for s in scores))
        value["qualifies"]=value["full_budget"] and len(set(counts))>1
    save(summary,value)
    status("screened" if stage=="screen" else "evaluated_target",stage=stage,target=label,
           mean_recall_percent=value["mean_recall_percent"],elite_counts=[s["new_elites"] for s in scores],
           n=len(scores),qualifies=value.get("qualifies"))
    return value


async def screen(backend,sampler,cases,panel):
    path=OUT/"selection.json"
    if path.exists():return read(path)
    results={}
    for index,label in enumerate(panel["training_candidates"]):
        seeds=range(panel["seed_domains"]["screen"]+index*32,panel["seed_domains"]["screen"]+index*32+8)
        results[label]=await collect(backend,sampler,cases,panel,label,"screen",BASE,seeds)
    ranked=sorted((key for key,value in results.items() if value["qualifies"]),
                  key=lambda k:(results[k]["normalized_count_sd"],1-results[k]["mean_recall_percent"]/100),reverse=True)
    selected=ranked[:8]
    assert selected, "No candidate group displayed mixed terminal elite counts"
    result=dict(training_targets=selected,heldout_targets=panel["heldout"],
                screen={k:{n:v for n,v in val.items() if n!="episodes"} for k,val in results.items()})
    save(path,result)
    status("selection_complete",training_targets=selected,heldout_targets=panel["heldout"])
    return result


async def evaluate(backend,sampler,cases,panel,selection,stage,policy,include_train):
    root=OUT/"evaluation"/stage
    path=root/"summary.json"
    if path.exists():
        existing=read(path)
        assert existing["policy"]==policy
        return existing
    targets={}
    labels=list(selection["heldout_targets"])+(list(selection["training_targets"]) if include_train else [])
    for label in labels:
        index=list(panel["cases"]).index(label)
        n=panel["heldout_eval_replicates"] if label in selection["heldout_targets"] else panel["train_eval_replicates"]
        start=panel["seed_domains"]["evaluation"]+index*32
        targets[label]=await collect(backend,sampler,cases,panel,label,stage,policy,range(start,start+n))
    value=dict(policy=policy,targets=targets,
        heldout_macro_recall=mean(targets[k]["mean_recall_percent"] for k in selection["heldout_targets"]))
    if include_train:value["train_macro_recall"]=mean(targets[k]["mean_recall_percent"] for k in selection["training_targets"])
    save(path,value)
    status("evaluation_complete",stage=stage,heldout_macro_recall=value["heldout_macro_recall"],
           train_macro_recall=value.get("train_macro_recall"))
    return value


def compare(base,after,labels):
    deltas={}
    for label in labels:
        a,b=base["targets"][label],after["targets"][label]
        assert [s["seed"] for s in a["episodes"]]==[s["seed"] for s in b["episodes"]]
        deltas[label]=b["mean_recall_percent"]-a["mean_recall_percent"]
    values=list(deltas.values())
    observed=abs(sum(values))
    p=sum(abs(sum(v*s for v,s in zip(values,signs)))>=observed-1e-9
          for signs in itertools.product((-1,1),repeat=len(values)))/2**len(values)
    return dict(target_delta_pp=deltas,macro_delta_pp=mean(values),target_unit_p=p,
                improved_targets=sum(v>1e-9 for v in values),regressed_targets=sum(v<-1e-9 for v in values))


async def experiment():
    backend,cases,panel=prepare()
    config=backend.config
    if not (OUT/"evaluation/base/summary.json").exists():
        service=tinker.ServiceClient(display_name=config["display_name"]+" base")
        succeeded=False
        try:
            sampler=backend.limit(await backend.meter.wait(service.create_sampling_client(base_model=BASE)))
            selection=await screen(backend,sampler,cases,panel)
            await evaluate(backend,sampler,cases,panel,selection,"base",BASE,True)
            succeeded=True
        finally:
            await asyncio.wait_for(service.close("success" if succeeded else "errored"),30)
    selection=read(OUT/"selection.json")
    base=read(OUT/"evaluation/base/summary.json")
    state_path=OUT/"resume.json"
    state=read(state_path) if state_path.exists() else dict(checkpoint=None,updates=0,groups=0,milestones={})
    succeeded=False
    try:
        status("opening_trainer",updates=state["updates"])
        save(OUT/"provider-info.json",await backend.connect(state["checkpoint"]))
        if state["checkpoint"] is None:
            state["checkpoint"]=await backend.save_state("multitarget20-update-000")
            save(state_path,state)
        await backend.prune({state["checkpoint"],*state["milestones"].values()},final=True)

        async def snapshot():
            return backend.limit(await backend.meter.wait(backend.training.save_weights_and_get_sampling_client()))

        async def discard(_):
            await backend.close(False)
            backend.service=None

        sampler=await snapshot()
        updates=state["updates"]
        train=selection["training_targets"]
        session=OUT/"sessions"/backend.training.model_id.replace(":","-")
        milestones=panel["eval_checkpoints"][1:]
        for group in range(state["groups"],config["max_groups"]):
            if updates in milestones[:-1]:
                await evaluate(backend,sampler,cases,panel,selection,f"update-{updates}",state["checkpoint"],False)
            if updates>=config["target_updates"]:
                break
            label=train[group%len(train)]
            row,graph=cases[label]
            behavior=f"{backend.training.model_id}/update-{updates}"
            folder=session/f"group-{group+1:03d}"
            start=panel["seed_domains"]["training"]+group*config["group_size"]
            seeds=range(start,start+config["group_size"])
            status("sampling_training",updates=updates,saved_updates=state["updates"],group=group+1,target=label,
                   new_assays=row["additional_budget"])
            started=time.monotonic()
            scores,traces=await backend.batch(sampler,folder,seeds,behavior,row,graph)
            sampling_seconds=time.monotonic()-started
            advantages,credit=parent.turn_advantages(scores,traces,assignment="reward_to_go")
            save(folder/"credit.json",credit)
            signal=any(a!=0 for lane in advantages for a in lane)
            metrics=score_summary(scores,traces)
            updating_seconds=None
            if signal:
                chunks=parent.split_records(traces,advantages,config["backward_token_budget"],config["backward_max_records"])
                status("updating",updates=updates,saved_updates=state["updates"],group=group+1,target=label,
                       chunks=len(chunks),mean_recall_percent=metrics["mean_recall_percent"])
                started=time.monotonic()
                diagnostics,optim=await parent.guarded_update(backend.training,chunks,config,behavior,discard,
                                    pipeline_depth=4,await_call=backend.meter.wait)
                updating_seconds=time.monotonic()-started
                updates+=1
                save(folder/"native-ppo.json",diagnostics)
                save(folder/"optimizer.json",optim.model_dump(mode="json"))
                metrics.update(loss=diagnostics["loss_sum"],gradient_norm=optim.metrics["unclipped_grad_l2:mean"])
            metrics.update(group=group+1,updates=updates,target=label,signal=signal,
                sampling_seconds=sampling_seconds,updating_seconds=updating_seconds,elite_counts=[s["new_elites"] for s in scores])
            save(folder/"metrics.json",metrics)
            if (signal and updates%5==0) or group+1==config["max_groups"]:
                if updates!=state["updates"]:
                    state["checkpoint"]=await backend.save_state(f"multitarget20-update-{updates:03d}")
                state.update(updates=updates,groups=group+1)
                if updates in milestones:state["milestones"][str(updates)]=state["checkpoint"]
                save(state_path,state)
                await backend.prune({state["checkpoint"],*state["milestones"].values()},final=True)
            status("trained_group",saved_updates=state["updates"],**metrics)
            if signal:sampler=await snapshot()
        assert state["updates"]==updates
        final=await evaluate(backend,sampler,cases,panel,selection,f"update-{updates}",state["checkpoint"],True)
        evaluations={"base":base}
        for step in milestones[:-1]:
            path=OUT/f"evaluation/update-{step}/summary.json"
            if path.exists():evaluations[f"update-{step}"]=read(path)
        evaluations[f"update-{updates}"]=final
        outcome="complete" if updates==config["target_updates"] else "group_cap"
        save(OUT/"report.json",dict(status=outcome,updates=updates,groups=state["groups"],checkpoint=state["checkpoint"],
            selection=selection,config=config,evaluations=evaluations,
            heldout_vs_base={k:compare(base,v,selection["heldout_targets"]) for k,v in evaluations.items() if k!="base"},
            train_final_vs_base=compare(base,final,train)))
        status(outcome,updates=updates,groups=state["groups"])
        succeeded=True
    finally:
        await backend.close(succeeded)


async def run():
    retries=Counter()
    while True:
        try:
            await experiment()
            return
        except (parent.LikelihoodMismatch,TimeoutError,tinker.APIConnectionError,
                tinker.RateLimitError,tinker.InternalServerError,tinker.TinkerError) as exc:
            recoverable=isinstance(exc,(parent.LikelihoodMismatch,TimeoutError,tinker.APIConnectionError,
                                       tinker.RateLimitError,tinker.InternalServerError))
            expired="expired due to lack of heartbeat activity" in str(exc)
            if not (recoverable or expired):raise
            path=OUT/"resume.json"
            saved=read(path) if path.exists() else dict(updates=0,checkpoint="base screening")
            retries[saved["checkpoint"]]+=1
            count=retries[saved["checkpoint"]]
            save(OUT/f"interruption-{time.time_ns()}.json",dict(error=str(exc),saved_updates=saved["updates"],
                retry=count,likelihood_audit=getattr(exc,"audits",None)))
            if count>4:raise
            status("recovering",saved_updates=saved["updates"],error=type(exc).__name__,retry=count)
            await asyncio.sleep(min(60,15*count))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if "--preflight" in sys.argv:prepare()
        elif not (OUT/"report.json").exists():
            try:asyncio.run(run())
            except BaseException as exc:
                status("interrupted",error=type(exc).__name__,reason=str(exc))
                raise
