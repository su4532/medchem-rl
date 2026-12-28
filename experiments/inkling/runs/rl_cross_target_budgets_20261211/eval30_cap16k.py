"""Matched base/checkpoint-100 evaluation with the full 30% allowance and 16,384-token cap."""
import asyncio
import fcntl
import gzip
from importlib.util import module_from_spec,spec_from_file_location
import json
from pathlib import Path
import statistics
import sys
import time

import tinker

ROOT=Path(__file__).resolve().parent
PRIOR=ROOT.parent/"rl_cross_target_base100_20261210"
spec=spec_from_file_location("cross_target_engine",PRIOR/"run100_resume.py")
module=module_from_spec(spec)
spec.loader.exec_module(module)
read,save,digest=module.read,module.save,module.digest
Backend,FREE_MODEL=module.Backend,module.FREE_MODEL
OUT=ROOT/"results/eval30-cap16k"
CAP=16384

import provider
original_observation=provider.observation

def observation_with_cap(ep,feedback,contract):
    obs=original_observation(ep,feedback,contract)
    obs["response_token_limit"]=CAP
    return obs

provider.observation=observation_with_cap
module.observation=observation_with_cap
CONCURRENT_ROLLOUTS=16


def status(phase,**details):
    save(OUT/"progress.json",dict(phase=phase,at=time.time(),**details))
    print(json.dumps(dict(phase=phase,**details)),flush=True)


def prepare():
    parent=read(PRIOR/"results/plan.json")
    end=read(PRIOR/"results/resume.json")
    result=read(PRIOR/"results/report.json")
    assert result["status"]=="complete" and end["updates"]==100 and result["checkpoint"]==end["checkpoint"]
    manifest=read(module.CANONICAL/"manifest.private.json")["environments"]
    cases={}; audited={}
    cfg=dict(parent["config"],max_new_tokens=CAP,display_name="Cross-target full 30% evaluation, 16K cap")
    assert cfg["model"]==FREE_MODEL
    module.engine.ROOT=ROOT
    module.engine.OUT=OUT
    backend=Backend(cfg,module.engine.Meter(cfg))
    backend.semaphore=asyncio.Semaphore(CONCURRENT_ROLLOUTS)
    for label,c in parent["cases"].items():
        if c["split"]!="test":
            continue
        eid=c["environment_id"]; item=manifest[eid]
        ipath,gpath=Path(item["input_path"]),Path(item["graph_path"])
        assert digest(ipath)==c["input_sha256"] and digest(gpath)==c["graph_sha256"]
        r=dict(read(ipath),prefix_actions=[])
        raw=gpath.read_bytes()
        g=json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
        assert r["budget_percent"]==30 and r["total_budget"]==len(g["nodes"])*30//100
        assert r["additional_budget"]==r["total_budget"]-1
        ep=module.Episode(r,g); ob=module.observation(ep,(),cfg["contract"])
        assert ob["measurements_remaining"]==r["additional_budget"] and ep.score()["elite_count"]==c["elite_count"]
        messages,prompt,_=module.render(backend.renderer,ob,cfg)
        save(OUT/"initial-prompts"/f"{label}.json",dict(messages=messages,token_ids=prompt.to_ints()))
        cases[label]=(r,g)
        audited[label]=dict(environment=eid,compounds=len(g["nodes"]),new_assays=r["additional_budget"],
            elite_count=c["elite_count"],start=ep.to_id[r["start_id"]],protein_sequence_sha256=c["protein_sequence_sha256"])
    plan=dict(budget_percent=30,count_start=True,checkpoint=end["checkpoint"],model=FREE_MODEL,
        seeds=parent["eval_seeds"],cases=audited,configuration=cfg,concurrency=CONCURRENT_ROLLOUTS,
        prior_plan_sha256=digest(PRIOR/"results/plan.json"),runner_sha256=digest(__file__),
        transport_sha256=digest(PRIOR/"run100_resume.py"))
    f=OUT/"plan.json"
    if f.exists():
        assert read(f)==plan
    save(f,plan)
    return backend,cases,plan


async def run_arm(backend,cases,plan,arm):
    folder=OUT/arm
    version=FREE_MODEL if arm=="base" else plan["checkpoint"]
    done_path=folder/"summary.json"
    if done_path.exists():
        ready=read(done_path)
        assert ready["checkpoint"]==version
        return ready
    service=tinker.ServiceClient(display_name=backend.config["display_name"]+" "+arm)
    ok=False
    try:
        status("opening_sampler",arm=arm)
        if arm=="base":
            cli=await backend.meter.wait(service.create_sampling_client(base_model=FREE_MODEL))
        else:
            trainer=await backend.meter.wait(service.create_training_client_from_state(version))
            assert trainer.get_info().model_data.model_name==FREE_MODEL
            cli=await backend.meter.wait(trainer.save_weights_and_get_sampling_client())
        limited=backend.limit(cli)
        active=asyncio.Semaphore(CONCURRENT_ROLLOUTS)
        finished=0
        async def evaluate(label,idx,seed):
            nonlocal finished
            episode_dir=folder/label/f"sample-{idx:02d}"
            async with active:
                row,graph=cases[label]
                result,_=await backend.episode(limited,episode_dir,seed,version,row,graph)
                assert result["seed"]==seed and result["behavior_version"]==version
                finished+=1
                status("sampling",arm=arm,completed=finished,expected=len(cases)*len(plan["seeds"]),latest_target=label)
                return label,idx,result

        tasks=[]
        async with asyncio.TaskGroup() as executor:
            for idx,seed in enumerate(plan["seeds"]):
                for label in cases:
                    tasks.append(executor.create_task(evaluate(label,idx,seed)))
        staged={t:{} for t in cases}
        for task in tasks:
            label,idx,result=task.result()
            staged[label][idx]=result
        targets={}
        for name,rows in staged.items():
            episodes=[r for _,r in sorted(rows.items())]
            targets[name]=dict(**module.metrics(episodes),episodes=episodes,assays=plan["cases"][name]["new_assays"],
                mean_assays_used=statistics.mean(x["new_assays"] for x in episodes))
        value=dict(checkpoint=version,targets=targets)
        save(done_path,value)
        ok=True
        return value
    finally:
        await asyncio.wait_for(service.close("success" if ok else "errored"),30)


async def run():
    backend,cases,plan=prepare()
    checkpoint=await run_arm(backend,cases,plan,"checkpoint-100")
    base=await run_arm(backend,cases,plan,"base")
    report=dict(status="complete",assay_budget_percent=30,assays_by_target={k:x["new_assays"] for k,x in plan["cases"].items()},
        comparison=module.comparison(base,checkpoint,"test"),scored_targets=list(cases),paired_seeds=plan["seeds"],
        sampled_policies=dict(base=base,checkpoint_100=checkpoint),
        scope="Four held-out targets at the 30% assay allowance and 16384 completion tokens. Prompt and sampling caps both use 16384.")
    save(OUT/"report.json",report)
    status("complete")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if "--preflight" in sys.argv:
            prepare()
        elif not (OUT/"report.json").exists():
            try:
                asyncio.run(run())
            except BaseException as e:
                status("interrupted",error=type(e).__name__,reason=str(e))
                raise
