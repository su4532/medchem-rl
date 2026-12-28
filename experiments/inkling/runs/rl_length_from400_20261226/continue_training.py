"""Separate main continuation from 400 to 450. Preserve the original experiment."""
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
PREV=ROOT.parent/'rl_length_from365_20261225'
TARGET=450
OUT=ROOT/'results'
sys.path[:0]=[str(SRC),str(PILOT)]
import multienv_train as orig
from multienv_train import tinker,parent,read,save,digest,provider,status,score_summary,evaluate,compare
import length_cost as cost

def pin(path,v):
    if path.exists():assert read(path)==v, str(path)
    else:save(path,v)

def origin():
    state=read(ROOT/'origin.json')
    assert read(PREV/'results/resume.json')==state
    assert state['updates']==400 and state['groups']==411
    assert state['checkpoint'].endswith('/weights/length365-update-400')
    assert state['milestones']==dict(read(OLD/'resume.json')['milestones'], **{'400':state['checkpoint']})
    assert digest(ROOT/'origin.json')=='8216a59089fb86c19c526d78fd6a829bc5540aa42894ab4c365d8adeab9f78f0'
    assert digest(PREV/'results/report.json')=='fbdba7da3fde471dadd708eb5485034225cb24d09d869e2876c5ef77a4012bc8'
    old_report=read(PREV/'results/report.json')
    assert old_report['status']=='complete' and old_report['checkpoint']==state['checkpoint']
    assert old_report['evaluations']['update-400']==read(PREV/'results/evaluation/update-400/summary.json')
    assert state['milestones']['300']==read(PILOT/'plan.json')['origin']
    return state

def base_setup():
    orig.OUT=OUT
    b,cases,panel=orig.prepare()
    parent.engine.ROOT=ROOT
    parent.engine.OUT=OUT
    assert read(OUT/'runtime-plan.json')==read(OLD/'runtime-plan.json')
    cfg=b.config
    assert cfg['target_updates']==400 and cfg['group_size']==8 and cfg['effort']==.05
    assert cfg['model']==orig.BASE and cfg['rank']==8 and cfg['loss_divisor']==16384
    assert cfg['max_new_tokens']==cost.LIMIT==16384 and cfg['auxiliary_progress_weight']==0
    assert (cost.THRESHOLD,cost.MAX_ELITES,cost.CUTOFF_ELITES)==(8192,.1,.5) and cfg['clip']==.2
    prior=read(PREV/'plan.json')
    assert cfg==prior['original_config'] and prior['pipeline_depth']==4
    assert digest(PREV/'continue_training.py')==prior['source_sha256']
    assert digest(PREV/'plan.json')=='cad14ba07658dad98f1efec5ce4e1d71e5236647c12af610b3b43d21b1f1b664'
    assert digest(cost.__file__)==digest(PREV/'length_cost.py')==prior['cost_sha256']
    assert read(OUT/'runtime-plan.json')==prior['original_runtime']
    assert digest(OLD/'selection.json')==prior['selection_sha256']
    assert digest(OLD/'evaluation/base/summary.json')==prior['base_sha256']
    assert cfg['model']=='thinkingmachines/Inkling-2-Mini:peft:65536:free'
    assert panel['heldout_eval_replicates']==8
    # Keep the original run configuration immutable. Extend only the end point and schedule.
    assert cfg['eval_checkpoints']==panel['eval_checkpoints']==[0,100,200,300,400]
    cfg.update(target_updates=TARGET,eval_checkpoints=[0,100,200,300,400,TARGET],
               display_name='Human cross-target PPO 20 percent, 401 to 450')
    cost.verify_tokenizer(b.renderer.tokenizer)
    return b,cases,panel

def prepare():
    b,cases,panel=base_setup()
    cfg=b.config
    old=origin()
    selection=read(OLD/'selection.json')
    assert len(selection['training_targets'])==len(selection['heldout_targets'])==8
    pin(OUT/'selection.json',selection)
    if not (OUT/'resume.json').exists():save(OUT/'resume.json',old)
    state=read(OUT/'resume.json')
    assert 400<=state['updates']<=TARGET and state['groups']>=old['groups']
    if state['updates']==400:assert state['checkpoint']==old['checkpoint']
    else:assert state['checkpoint'].endswith('/weights/length400-update-%03d'%state['updates'])
    assert all(state['milestones'][k]==v for k,v in old['milestones'].items())
    for item in b.owned:
        assert '/weights/length400-update-' in item['path'] and item['path'] not in old['milestones'].values()
    assert selection==read(PREV/'results/selection.json')
    ref=read(PREV/'results/evaluation/update-400/summary.json')
    for label in selection['heldout_targets']:
        seed=panel['seed_domains']['evaluation']+list(panel['cases']).index(label)*32
        assert [e['seed'] for e in ref['targets'][label]['episodes']]==list(range(seed,seed+8))
    assert b.meter.path.parent==OUT and b.owned_path.parent==OUT
    pin(ROOT/'plan.json',dict(origin=old,original=SRC.name,preceding=PREV.name,preceding_plan=digest(PREV/'plan.json'),selection_sha256=digest(OLD/'selection.json'),
        panel_sha256=digest(SRC/'panel-plan.json'),base_sha256=digest(OLD/'evaluation/base/summary.json'),
        original_runtime=read(OLD/'runtime-plan.json'),source_sha256=digest(__file__),
        cost_sha256=digest(cost.__file__),original_config=cfg,
        cost=dict(threshold=cost.THRESHOLD,limit=cost.LIMIT,max_elites=cost.MAX_ELITES,cutoff_elites=cost.CUTOFF_ELITES,
                  timing='Once on current sampled completion after leave-one-out advantage. Subtract 0.50 elite on a length stop instead of the ramp.'),
        pipeline_depth=4,first_group=old["groups"]+1,final_update=TARGET,eval_heldout_only=True,assay_budget_percent=20,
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
                assert math.isclose(t['local_cost']*s['elite_count'],.50)
            elif t['reasoning']<=cost.THRESHOLD:
                assert t['original']==t['applied']
            else:
                expected=.10*(t['reasoning']-8192)/8192
                assert math.isclose(t['local_cost']*s['elite_count'],expected)
    return values,record,audit,metrics

def ready():
    assert (PILOT/'STOP').is_file(), 'The cancelled pilot must remain stopped'
    if any((x/'STOP').exists() for x in [SRC,EVAL,PREV,ROOT]):raise RuntimeError('Stopped by request')
    v=read(EVAL/'results/VERIFIED')
    assert v['report_sha256']==digest(EVAL/'results/report.json')
    assert v['plan_sha256']==digest(EVAL/'evaluation-plan.json')
    assert v['replayed']==128 and v['adjusted']==64
    check=read(ROOT/'verified.json')
    assert check['source']==digest(__file__) and check['cost']==digest(cost.__file__)
    assert check['test_sha256']==digest(ROOT/'verify_reward.py') and check['groups']==16
    assert check['reference_plan']==digest(PREV/'plan.json')
    assert check['replay_sources']==digest(ROOT/'replay-sources.json')
    assert check['cutoffs']==check['negative_cutoffs']==36
    assert check['neutral_fixed']==21 and check['positive_reversed']==0
    assert check['native_guard'] and check['optimizer_simulated']
    for name in ['medchem-length-from365.service','medchem-length-from350.service','medchem-multitarget20-ppo400.service','medchem-length-pilot.service']:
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
        milestones=config["eval_checkpoints"][1:]
        for group in range(state["groups"],config["max_groups"]):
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
                    state["checkpoint"]=await backend.save_state(f"length400-update-{updates:03d}")
                state.update(updates=updates,groups=group+1)
                if updates in milestones:state["milestones"][str(updates)]=state["checkpoint"]
                save(state_path,state)
                await backend.prune({state["checkpoint"],*state["milestones"].values()},final=True)
            status("trained_group",saved_updates=state["updates"],**metrics)
            if signal:sampler=await snapshot()
        assert state["updates"]==updates==TARGET, "Group limit reached before the requested update"
        assert state["checkpoint"]==state["milestones"][str(TARGET)]
        ready()
        final=await evaluate(backend,sampler,cases,panel,selection,f"update-{updates}",state["checkpoint"],False)
        held=selection["heldout_targets"]
        assert list(final["targets"])==held and all(len(final["targets"][k]["episodes"])==8 for k in held)
        evaluations={"base":base}
        for step in milestones[:-1]:
            source=PREV/"results" if step==400 else OLD
            evaluations[f"update-{step}"]=read(source/f"evaluation/update-{step}/summary.json")
        evaluations[f"update-{updates}"]=final
        def details(v):
            groups=[v["targets"][k] for k in held]
            episodes=[e for q in groups for e in q["episodes"]]
            assert len(episodes)==64
            assert all(e["behavior_version"]==v["policy"] for e in episodes)
            assert math.isclose(v["heldout_macro_recall"],mean(e["elite_recall_percent"] for e in episodes))
            return dict(recall_pct=v["heldout_macro_recall"],rollouts=len(episodes),
                cutoffs=sum(e["termination"]=="output_limit" for e in episodes),
                invalid_including_cutoffs=sum(q["invalid_actions"] for q in groups),
                tokens_per_assay=sum(e["output_tokens"] for e in episodes)/sum(e["new_assays"] for e in episodes),
                distinct_first=mean(len({e["measured_node_ids"][1] for e in q["episodes"] if e["new_assays"]}) for q in groups),
                distinct_paths=mean(len({tuple(e["measured_node_ids"][1:]) for e in q["episodes"]}) for q in groups))
        stats={k:details(v) for k,v in evaluations.items()}
        delta=compare(evaluations["update-400"],final,held)
        save(OUT/"report.json",dict(status="complete",updates=updates,groups=state["groups"],checkpoint=state["checkpoint"],
            selection=selection,config=config,evaluations=evaluations,continuation=read(ROOT/"plan.json"),
            heldout_vs_base={k:compare(base,v,held) for k,v in evaluations.items() if k!="base"},
            heldout_vs_400=delta,heldout_summary=stats))
        status("complete",updates=updates,groups=state["groups"],heldout=stats["update-450"],vs_400=delta)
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
            print('Prepared 400 to 450',digest(ROOT/'plan.json'))
        elif sys.argv[1:]==['--run']:
            if not (OUT/'report.json').exists():
                with (OLD/'run.lock').open('r') as main, (PILOT/'results/run.lock').open('r') as pilot, (PREV/'results/run.lock').open('r') as prior:
                    for fd in (main,pilot,prior):fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    try:asyncio.run(run())
                    except BaseException as exc:
                        status('interrupted',error=type(exc).__name__)
                        raise
        else:raise SystemExit('Use --check or --run')
