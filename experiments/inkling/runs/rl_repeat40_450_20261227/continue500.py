"""Continue the verified trajectory to 500 only after both pilot stages pass."""
import asyncio,math
from statistics import mean
import pilot
from shared import *
import gate,verify
assert Path(pilot.__file__).resolve()==ROOT/"pilot.py" and verify.pilot is pilot
OUT=ROOT/'main'
EVAL=ROOT/'heldout'
CFILES=('verify_stage.py','continue500.py','gate.py','continuation.json','continue.sh','check_continuation.py')
def hashes():
    return {f:digest(ROOT/f) for f in (*pilot.FILES,*CFILES)}

def decide():
    assert read(ROOT/'continuation-tests.json')==dict(passed=True,hashes=hashes())
    outcome=gate.gate()
    pin(ROOT/'decision.json',outcome)
    return outcome

def make_plan(outcome,out=OUT):
    assert outcome['accepted'] and all(outcome['checks'].values())
    rule=gate.settings()
    previous=read(ROOT/'stage2/plan.json')
    b,cases,original=setup(out,'Repeat40 async 32 continuation to 500 after paired PPO pilot')
    ref=read(pilot.REFERENCE/'plan.json')
    assert ref['origin']==original and previous['bounds']==ref['bounds'] and previous['rule']==pilot.RULE
    assert ref['native']==digest(pilot.native.__file__) and ref['training_credit']==digest(t.__file__) and ref['cost']==digest(t.cost.__file__)
    b.bounds=ref['bounds']
    b.semaphore=asyncio.Semaphore(32)
    n=2*rule['max_additional_pairs']
    b.config.update(target_updates=rule['target_updates'],max_groups=n,eval_checkpoints=[500])
    assert all(v==previous['config'][k] for k,v in b.config.items() if k not in ('target_updates','max_groups','display_name','eval_checkpoints'))
    assert n==100 and b.config['target_updates']==500
    order=[previous['group_order'][i%8] for i in range(n)]
    start_seed=previous['group_seed0']+64
    assert start_seed==ref['group_seed0']+128
    plan=dict(previous,stage=3,origin=outcome['origin'],start=outcome['start_update'],group_order=order,
        group_seed0=start_seed,groups=n,config=b.config,sources=hashes(),decision=outcome)
    assert plan['start']<500 and plan['start']+n//2>=500
    ctrl=read(ROOT.parent/'rl_async32_450_20261227/main/plan.json')
    for k in ('max_active_requests','groups_per_update','group_weight','bounds','group_seed0','group_order','assay_budget_percent','pipeline_depth','backlog_max_policy_lag'):
        assert ctrl[k]==plan[k]
    assert all(plan['config'][k]==v for k,v in ctrl['config'].items() if k!='display_name')
    pin(out/'plan.json',plan)
    return b,cases,plan

def check_checkpoint(out,plan,checkpoint):
    if checkpoint==plan['origin']:
        assert read(ROOT/'stage2/verified.json')['checkpoint']==checkpoint
    else:
        assert any(c['path']==checkpoint and c['kind']=='state' and not c['deleted'] for c in read(out/'owned-checkpoints.json'))

async def train(outcome):
    assert not list(OUT.rglob('reject.json'))
    b,cases,plan=make_plan(outcome)
    if not (OUT/'report.json').exists():
        ok=False
        try:
            monitor=Status()
            event(OUT,'opening_trainer',start=plan['start'],target=500,cap=32)
            result=await pilot.run(b,cases,plan,OUT,monitor)
            ok=result['updates']==500
            assert ok,'Maximum group count reached without reaching step 500'
        finally:
            await pilot.close(b,ok,OUT)
    state=read(OUT/'resume.json')
    assert state['updates']==500
    check_checkpoint(OUT,plan,state['checkpoint'])
    if not (OUT/'verified.json').exists():
        event(OUT,'verifying',updates=500)
        verify.verify_records(OUT,b,cases,plan)
    v=pilot.check_report(OUT)
    assert v['checkpoint']==state['checkpoint'] and v['steps']==500-plan['start']
    event(OUT,'verified',updates=500,checkpoint=v['checkpoint'])

def eval_setup(out=EVAL):
    orig.OUT=out
    b,cases,panel=orig.prepare()
    parent.engine.ROOT=ROOT
    parent.engine.OUT=out
    selection=read(PREV/'results/selection.json')
    previous=read(PREV/'results/report.json')
    assert digest(PREV/'results/report.json')=='2b5f58e3de66c79c137f3ebd1e70b69d57955667ed5da2049d2d5a1d032c298d'
    assert previous['selection']==selection and read(out/'runtime-plan.json')==read(PREV/'results/runtime-plan.json')
    assert all(v==previous['config'][k] for k,v in b.config.items() if k not in ('target_updates','max_groups','display_name','eval_checkpoints'))
    held=selection['heldout_targets']
    assert len(held)==8 and panel['heldout_eval_replicates']==8 and not set(held)&set(selection['training_targets'])
    assert panel['assay_budget_percent']==20 and b.config['model']==orig.BASE
    b.config['display_name']='Repeat40 held-out 500 from paired async PPO'
    b.semaphore=asyncio.Semaphore(32)
    seeds={}
    for label in held:
        start=panel['seed_domains']['evaluation']+list(panel['cases']).index(label)*32
        seeds[label]=list(range(start,start+8))
        for name in ['base','update-450']:
            ref=previous['evaluations'][name]['targets'][label]
            assert [s['seed'] for s in ref['episodes']]==seeds[label]
    return b,cases,panel,selection,previous,seeds

def aggregate(v,labels):
    groups=[v['targets'][k] for k in labels]
    eps=[e for q in groups for e in q['episodes']]
    assert len(eps)==64 and all(e['behavior_version']==v['policy'] for e in eps)
    assert math.isclose(v['heldout_macro_recall'],mean(e['elite_recall_percent'] for e in eps))
    completed=sum(e['new_assays'] for e in eps)
    return dict(recall_pct=v['heldout_macro_recall'],rollouts=len(eps),
        cutoffs=sum(e['termination']=='output_limit' for e in eps),
        invalid_including_cutoffs=sum(q['invalid_actions'] for q in groups),
        tokens_per_assay=sum(e['output_tokens'] for e in eps)/completed if completed else None,
        distinct_first=mean(len({e['measured_node_ids'][1] for e in q['episodes'] if e['new_assays']}) for q in groups),
        distinct_paths=mean(len({tuple(e['measured_node_ids'][1:]) for e in q['episodes']}) for q in groups))

async def evaluate():
    v=pilot.check_report(OUT)
    state=read(OUT/'resume.json')
    assert v['checkpoint']==state['checkpoint'] and state['updates']==500 and not list(OUT.rglob('reject.json'))
    checkpoint=v['checkpoint']
    b,cases,panel,selection,previous,seeds=eval_setup()
    held=selection['heldout_targets']
    stage='update-500'
    pin(EVAL/'plan.json',dict(sources=hashes(),checkpoint=checkpoint,targets=held,seeds=seeds,assay_budget=20,
        comparison=['base','update-450'],max_active_requests=32,config=b.config))
    root=EVAL/'evaluation'/stage
    if not (root/'summary.json').exists():
        ok=False
        try:
            await connect(b,state,EVAL)
            sampler=b.limit(await b.meter.wait(b.training.save_weights_and_get_sampling_client(kind='snapshot')))
            for i in (0,4):
                results=await asyncio.gather(*(orig.collect(b,sampler,cases,panel,label,stage,checkpoint,seeds[label])
                                               for label in held[i:i+4]),return_exceptions=True)
                for result in results:
                    if isinstance(result,BaseException):raise result
            await orig.evaluate(b,sampler,cases,panel,selection,stage,checkpoint,False)
            ok=True
        finally:
            await pilot.close(b,ok,EVAL)
    final=read(root/'summary.json')
    assert final['policy']==checkpoint and list(final['targets'])==held
    for label in held:
        d=root/label
        row,graph=cases[label]
        scores=[];lanes=[]
        for j,seed in enumerate(seeds[label]):
            s,l=verify.replay(b,row,graph,d/f'sample-{j:02d}',checkpoint,seed)
            scores.append(s);lanes.append(l)
        assert final['targets'][label]==dict(policy=checkpoint,episodes=scores,**t.score_summary(scores,lanes))
    summaries={stage:aggregate(final,held)}
    compare={}
    for k in ['base','update-450']:
        ref=previous['evaluations'][k]
        summaries[k]=aggregate(ref,held)
        assert summaries[k]==previous['heldout_summary'][k]
        compare[k]=orig.compare(ref,final,held)
    pin(EVAL/'report.json',dict(status='complete',updates=500,checkpoint=checkpoint,assay_budget_percent=20,
        evaluation=final,heldout_summary=summaries,paired_target_sign_flips_vs=compare))
    pin(EVAL/'verified.json',dict(checkpoint=checkpoint,updates=500,rollouts=64,heldout=held,
        hashes={f:digest(EVAL/f) for f in ['report.json','plan.json','evaluation/update-500/summary.json']}))
    event(EVAL,'verified',updates=500,summary=summaries,comparisons=compare)

async def main():
    lock=locked()
    outcome=decide()
    if not outcome['accepted']:
        print('Continuation withheld',outcome['checks'],flush=True)
        return
    print('Accepted',outcome['checks'],flush=True)
    t.ready()
    for fn,d in ((train,OUT),(evaluate,EVAL)):
        retries=Counter()
        while True:
            if (ROOT/'STOP').exists() or list(OUT.rglob('reject.json')):
                raise RuntimeError('Stopped or rejected')
            try:
                if fn==train:await train(outcome)
                else:await evaluate()
                break
            except (TimeoutError,tinker.APIConnectionError,tinker.RateLimitError,tinker.InternalServerError) as exc:
                if list(OUT.rglob('reject.json')) or (ROOT/'STOP').exists():raise
                saved=read(OUT/'resume.json') if (OUT/'resume.json').exists() else dict(checkpoint=outcome['origin'])
                ck=saved['checkpoint']
                retries[ck]+=1
                save(d/f'interruption-{time.time_ns()}.json',dict(reason=type(exc).__name__,checkpoint=ck,retry=retries[ck]))
                if retries[ck]>2 or sum(retries.values())>4:raise
                event(d,'recovering',reason=type(exc).__name__,checkpoint=ck)
                await asyncio.sleep(45*retries[ck])
if __name__=='__main__':
    assert sys.argv[1:] in (['--run'],['--preflight'])
    assert read(ROOT/'continuation-tests.json')==dict(passed=True,hashes=hashes())
    if sys.argv[1:]==['--run']:asyncio.run(main())
