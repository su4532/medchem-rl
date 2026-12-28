"""Separate main continuation after the 350 checkpoint. Preserve the original experiment."""
import os, sys, math, asyncio, time, fcntl, json, subprocess
from collections import Counter
from pathlib import Path
from statistics import mean

assert __debug__
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'rl_multitarget20_ppo400_20261223'
OLD=SRC/'results'
PILOT=ROOT.parent/'rl_length_pilot_20261225'
EVAL=ROOT.parent/'rl_effort_full_20261225'
OUT=ROOT/'results'
sys.path[:0]=[str(SRC),str(PILOT)]
import multienv_train as orig
from multienv_train import tinker,parent,read,save,digest,provider,status,score_summary,evaluate,compare
import tail_cost as cost

def pin(path,v):
    if path.exists():assert read(path)==v, str(path)
    else:save(path,v)

def origin():
    state=read(EVAL/'paused.json')
    assert read(OLD/'resume.json')==state
    assert state['updates']==350 and state['groups']==361 and state['checkpoint'].endswith('/weights/multitarget20-update-350')
    assert state['milestones']['300']==read(PILOT/'plan.json')['origin']
    return state

def prepare():
    orig.OUT=OUT
    b,cases,panel=orig.prepare()
    parent.engine.ROOT=ROOT
    parent.engine.OUT=OUT
    assert read(OUT/'runtime-plan.json')==read(OLD/'runtime-plan.json')
    cfg=b.config
    assert cfg['target_updates']==400 and cfg['group_size']==8 and cfg['effort']==.05
    assert cfg['model']==orig.BASE and cfg['rank']==8 and cfg['loss_divisor']==16384
    assert cfg['max_new_tokens']==cost.LIMIT==16384 and cfg['auxiliary_progress_weight']==0
    assert cost.THRESHOLD==12288 and cost.MAX_ELITES==.1 and cfg['clip']==.2
    assert digest(cost.__file__)==read(PILOT/'plan.json')['code']['tail_cost.py']
    cost.verify_tokenizer(b.renderer.tokenizer)
    old=origin()
    selection=read(OLD/'selection.json')
    assert len(selection['training_targets'])==len(selection['heldout_targets'])==8
    pin(OUT/'selection.json',selection)
    if not (OUT/'resume.json').exists():save(OUT/'resume.json',old)
    state=read(OUT/'resume.json')
    assert 350<=state['updates']<=400 and state['groups']>=361
    if state['updates']==350:assert state['checkpoint']==old['checkpoint']
    else:assert state['checkpoint'].endswith('/weights/length350-update-%03d'%state['updates'])
    assert all(state['milestones'][k]==v for k,v in old['milestones'].items())
    for item in b.owned:assert '/weights/length350-update-' in item['path']
    assert b.meter.path.parent==OUT and b.owned_path.parent==OUT
    pin(ROOT/'plan.json',dict(origin=old,original=SRC.name,selection_sha256=digest(OLD/'selection.json'),
        panel_sha256=digest(SRC/'panel-plan.json'),base_sha256=digest(OLD/'evaluation/base/summary.json'),
        original_runtime=read(OLD/'runtime-plan.json'),source_sha256=digest(__file__),
        cost_sha256=digest(cost.__file__),original_config=cfg,
        cost=dict(threshold=cost.THRESHOLD,limit=cost.LIMIT,max_elites=cost.MAX_ELITES,
                  timing='Once on current sampled completion after leave-one-out advantage. Subtract maximum for a length stop.'),
        pipeline_depth=4,first_group=362,final_update=400,assay_budget_percent=20,
        evaluation_plan_sha256=digest(EVAL/'evaluation-plan.json'),
        sequence_notes={k:panel['cases'][k]['protein_sequence_status'] for k in selection['training_targets']+selection['heldout_targets']}))
    return b,cases,panel

def training_credit(scores,traces,tok=None):
    original,record=parent.turn_advantages(scores,traces,assignment='reward_to_go')
    values,audit=cost.adjust(scores,traces,original,True,check=tok)
    metrics=cost.summarize(audit,scores[0]['elite_count'])
    assert metrics['positive_reversed']==0
    for s,lane in zip(scores,audit,strict=True):
        assert s['turns']==len(lane) and s['output_tokens']==sum(t['generated'] for t in lane)
        assert sum(t['cutoff'] for t in lane)==int(s['termination']=='output_limit')
        assert math.isclose(sum(s['immediate_rewards'])*100,s['elite_recall_percent'],abs_tol=1e-9)
        for t in lane:
            if t['cutoff']:
                assert not t['committed'] and t['original']<=0 and t['applied']<0
                assert math.isclose(t['local_cost']*s['elite_count'],.1)
            elif t['reasoning']<=cost.THRESHOLD:
                assert t['original']==t['applied']
    return values,record,audit,metrics

def ready():
    if any((x/'STOP').exists() for x in [SRC,PILOT,EVAL,ROOT]):raise RuntimeError('Stopped by request')
    v=read(EVAL/'results/VERIFIED')
    assert v['report_sha256']==digest(EVAL/'results/report.json')
    assert v['plan_sha256']==digest(EVAL/'evaluation-plan.json')
    assert v['replayed']==128 and v['adjusted']==64
    check=read(ROOT/'verified.json')
    assert check['plan']==digest(ROOT/'plan.json') and check['groups']==24
    assert check['cutoffs']==check['negative_cutoffs']==38
    assert check['neutral_fixed']==16 and check['positive_reversed']==0
    assert check['native_guard'] and check['optimizer_simulated']
    for name in ['medchem-multitarget20-ppo400.service','medchem-length-pilot.service']:
        assert subprocess.check_output(['systemctl','--user','show',name,'-p','ActiveState','--value'],text=True).strip()=='inactive'

async def experiment():
    backend,cases,panel=prepare()
    config=backend.config
    ready()
    selection=read(OUT/'selection.json')
    base=read(OLD/'evaluation/base/summary.json')
    state_path=OUT/'resume.json'
    state=read(state_path)
    succeeded=False
    try:
        status("opening_trainer",updates=state["updates"])
        save(OUT/"provider-info.json",await backend.connect(state["checkpoint"]))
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
            ready()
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
            advantages,credit,audit,length_metrics=training_credit(scores,traces)
            save(folder/"applied.json",audit)
            save(folder/"credit.json",credit)
            signal=any(a!=0 for lane in advantages for a in lane)
            metrics=score_summary(scores,traces)
            metrics.update(length_metrics)
            updating_seconds=None
            if signal:
                ready()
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
                    state["checkpoint"]=await backend.save_state(f"length350-update-{updates:03d}")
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
            path=OLD/f"evaluation/update-{step}/summary.json"
            if path.exists():evaluations[f"update-{step}"]=read(path)
        evaluations[f"update-{updates}"]=final
        outcome="complete" if updates==config["target_updates"] else "group_cap"
        save(OUT/"report.json",dict(status=outcome,updates=updates,groups=state["groups"],checkpoint=state["checkpoint"],
            selection=selection,config=config,evaluations=evaluations,continuation=read(ROOT/"plan.json"),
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
            save(OUT/f"interruption-{time.time_ns()}.json",dict(error=type(exc).__name__,saved_updates=saved["updates"],
                retry=count,likelihood_audit=getattr(exc,"audits",None)))
            if count>4:raise
            status("recovering",saved_updates=saved["updates"],error=type(exc).__name__,retry=count)
            await asyncio.sleep(min(60,15*count))


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1:]==['--check']:
            prepare()
            print('Prepared 350 to 400',digest(ROOT/'plan.json'))
        elif sys.argv[1:]==['--run']:
            if not (OUT/'report.json').exists():
                with (OLD/'run.lock').open('r') as main, (PILOT/'results/run.lock').open('r') as pilot:
                    for fd in (main,pilot):fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    try:asyncio.run(run())
                    except BaseException as exc:
                        status('interrupted',error=type(exc).__name__)
                        raise
        else:raise SystemExit('Use --check or --run')
