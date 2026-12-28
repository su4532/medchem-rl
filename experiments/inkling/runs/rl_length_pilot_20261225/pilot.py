"""Matched resumption from update 300. One process and one Tinker training client at a time."""
import asyncio
from collections import Counter
from pathlib import Path
import json, os, sys, time, math, fcntl, subprocess
from statistics import mean
import tail_cost as cost

assert __debug__
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'rl_multitarget20_ppo400_20261223'
OLD=SRC/'results'
OUT=ROOT/'results'
START='tinker://PRIVATE/weights/multitarget20-update-300'
FREE='thinkingmachines/Inkling-2-Mini:peft:65536:free'
GROUPS=24
BATCH=8
TRAIN_SEED=874300000
EVAL_SEED=874310000
ARMS=('penalty','control')
sys.path.insert(0,str(SRC))
import multienv_train as orig
from multienv_train import read, save, digest, parent, provider, tinker
from report import compare, summarize_eval

def pin(path,data):
    if path.exists():
        if read(path)!=data: raise ValueError('Pinned file changed: '+str(path))
    else:save(path,data)

def status(phase,**fields):
    d=dict(phase=phase,at=time.time(),**fields)
    save(OUT/'progress.json',d)
    print(json.dumps(d),flush=True)

def preflight():
    # Redirect all writes before calling the original renderer and graph verifier.
    orig.OUT=OUT/'reference'
    old,cases,panel=orig.prepare()
    assert read(orig.OUT/'runtime-plan.json')==read(OLD/'runtime-plan.json')
    cfg=old.config
    assert cfg['model']==FREE and cfg['group_size']==BATCH and cfg['rank']==8
    assert cfg['effort']==.05 and cfg['contract']=='elite_recall' and cfg['auxiliary_progress_weight']==0
    assert cfg['max_new_tokens']==cost.LIMIT and cfg['loss_divisor']==16384 and cfg['clip']==.2
    assert panel['assay_budget_percent']==20 and panel['heldout_eval_replicates']==8
    cost.verify_tokenizer(old.renderer.tokenizer)
    selected=read(OLD/'selection.json')
    train=selected['training_targets']; hold=selected['heldout_targets']
    assert len(set(train))==len(train)==len(set(hold))==len(hold)==8 and not set(train)&set(hold)
    assert hold==panel['heldout'] and set(train)<=set(panel['training_candidates'])
    for target in train+hold:
        assert read(orig.OUT/'initial-prompts'/f'{target}.json')==read(OLD/'initial-prompts'/f'{target}.json')
    audit=read(ROOT/'verified-training.json')
    assert audit['checkpoint']==read(OLD/'resume.json')['milestones']['300']==START
    assert audit['training_order']==train and audit['totals']['positive_reversed']==0
    offset=audit['old_group_offset']
    schedule=[dict(group=i+1,target=train[(offset+i)%len(train)],seeds=list(range(TRAIN_SEED+i*BATCH,TRAIN_SEED+(i+1)*BATCH))) for i in range(GROUPS)]
    assert [r['target'] for r in schedule]==[r['target'] for r in audit['rows']]
    evals={label:list(range(EVAL_SEED+i*32,EVAL_SEED+i*32+BATCH)) for i,label in enumerate(hold)}
    seeds=[s for g in schedule for s in g['seeds']]+[s for v in evals.values() for s in v]
    assert len(set(seeds))==len(seeds) and min(seeds)>max(panel['seed_domains'].values())+800*BATCH
    plan=dict(source=SRC.name,origin=START,original_config=cfg,training=train,heldout=hold,
            source_runtime=read(OLD/'runtime-plan.json'),selection_sha256=digest(OLD/'selection.json'),
            schedule=schedule,eval_seeds=evals,offset=offset,pipeline_depth=4,checkpoint_every_groups=4,
            training_audit_sha256=digest(ROOT/'verified-training.json'),
            code={p.name:digest(p) for p in sorted(ROOT.glob('*.py'))},
            cost=dict(threshold=cost.THRESHOLD,limit=cost.LIMIT,max_elites=cost.MAX_ELITES,
                applies='Local subtraction after LOO and before signal selection, completion advantage only. Full charge once for sampled length stop.'),
            assessment='20 percent full-pool elite recall. Eight targets equally weighted, shared fresh seeds. All terminal outcomes count.',
            source_construct_notes={k:panel['cases'][k]['protein_sequence_status'] for k in train+hold})
    pin(ROOT/'plan.json',plan)
    return plan,cases

def prepare_backend(name,plan):
    folder=OUT/name
    orig.OUT=folder
    parent.engine.ROOT=ROOT
    parent.engine.OUT=folder
    cfg=dict(plan['original_config'],display_name='Inkling 20pct tail pilot '+name)
    return provider.Backend(cfg,parent.engine.Meter(cfg))

async def snapshot(b):
    return b.limit(await b.meter.wait(b.training.save_weights_and_get_sampling_client()))

def valid_scores(scores,traces,item,case):
    assert len(scores)==len(traces)==BATCH
    assert [s['seed'] for s in scores]==item['seeds']
    for s,records in zip(scores,traces,strict=True):
        assert s['environment_id']==case[0]['environment_id']
        assert s['total_budget']==case[0]['total_budget'] and s['starting_elite_recall_percent']==0
        assert s['turns']==len(records)
        assert s['new_assays']==len(s['immediate_rewards'])==sum(r['assay_committed'] for r in records)
        assert s['output_tokens']==sum(len(r['output_ids']) for r in records)
        assert math.isclose(100*sum(s['immediate_rewards']),s['elite_recall_percent'])
        assert s['termination'] in ('budget_exhausted','output_limit','protocol_failure','no_candidates')
        assert (s['termination']=='output_limit')==any(r['stop_reason']=='length' for r in records)
        assert all(r['seed']==s['seed'] for r in records)

async def evaluate(b,cases,plan,name,checkpoint,sampler):
    path=OUT/name/'eval'
    targets={}
    for label,seeds in plan['eval_seeds'].items():
        folder=path/label
        item=dict(seeds=seeds,target=label)
        status('evaluation',arm=name,target=label,complete_targets=len(targets),checkpoint=checkpoint)
        scores,records=await b.batch(sampler,folder,seeds,checkpoint,*cases[label])
        valid_scores(scores,records,item,cases[label])
        result=summarize_eval(scores,records)
        result.update(checkpoint=checkpoint,target=label,seeds=seeds)
        pin(folder/'evaluation.json',result)
        targets[label]=result
    pin(path/'summary.json',dict(checkpoint=checkpoint,targets=targets))
    status('evaluated',arm=name,checkpoint=checkpoint,recall=mean(t['recall'] for t in targets.values()),
           cutoffs=sum(t['cutoffs'] for t in targets.values()))

def initial():
    return dict(checkpoint=START,groups=0,updates=0,history=[],checkpoints=[])

async def train(b,plan,cases,arm,state,sampler):
    folder=OUT/arm
    updates=state['updates']
    history=list(state['history'])
    session=folder/'sessions'/b.training.model_id.replace(':','-')
    last=state['groups']
    async def discard(_):
        await b.close(False)
        b.service=None
    for item in plan['schedule'][last:]:
        b.check_time()
        g,label,seeds=item['group'],item['target'],item['seeds']
        group=session/f'group-{g:03d}'
        step=dict(arm=arm,group=g,target=label,updates=updates,committed=last)
        status('sampling_training',**step)
        behavior=f'{b.training.model_id}/update-{updates+300}'
        t0=time.monotonic()
        scores,traces=await b.batch(sampler,group,seeds,behavior,*cases[label])
        elapsed=time.monotonic()-t0
        valid_scores(scores,traces,item,cases[label])
        original,credit=parent.turn_advantages(scores,traces,assignment='reward_to_go')
        advantages,audit=cost.adjust(scores,traces,original,arm=='penalty')
        pin(group/'credit.json',credit)
        pin(group/'applied.json',audit)
        signal=any(v!=0 for row in advantages for v in row)
        metrics=orig.score_summary(scores,traces)
        metrics.update(cost.summarize(audit,scores[0]['elite_count']))
        metrics.update(sampling_seconds=elapsed,signal=signal,updating_seconds=0.,seeds=seeds)
        if signal:
            chunks=parent.split_records(traces,advantages,b.config['backward_token_budget'],b.config['backward_max_records'])
            status('updating',**step,chunks=len(chunks),cost_only=metrics['cost_only'])
            t0=time.monotonic()
            diag,optim=await parent.guarded_update(b.training,chunks,b.config,behavior,discard,
                pipeline_depth=plan['pipeline_depth'],await_call=b.meter.wait)
            updates+=1
            save(group/'native-ppo.json',diag)
            save(group/'optimizer.json',optim.model_dump(mode='json'))
            metrics.update(updating_seconds=time.monotonic()-t0,loss=diag['loss_sum'],
                gradient_norm=optim.metrics['unclipped_grad_l2:mean'])
        metrics.update(group=g,updates=updates,target=label,path=str(group.relative_to(folder)))
        save(group/'metrics.json',metrics)
        history.append(metrics)
        if g%plan['checkpoint_every_groups']==0 or g==GROUPS:
            if state['updates']!=updates:
                status('saving_state',arm=arm,group=g,updates=updates)
                ck=await b.save_state(f'length-{arm}-g{g:02d}-step{updates:02d}')
                state['checkpoint']=ck
                state['checkpoints'].append(dict(group=g,updates=updates,path=ck))
            last=g
            state.update(groups=g,updates=updates,history=history)
            save(folder/'resume.json',state)
        status('trained_group',arm=arm,group=g,committed=last,updates=updates,
               metrics=metrics)
        if signal:sampler=await snapshot(b)
    return sampler

async def run_stage(name,plan,cases):
    folder=OUT/name
    path=folder/'resume.json'
    state=read(path) if path.exists() else initial()
    assert state['groups']==len(state['history'])<=GROUPS
    assert all(m['target']==i['target'] and m['seeds']==i['seeds'] for m,i in zip(state['history'],plan['schedule']))
    if state['checkpoint']!=START:
        assert state['checkpoint']==state['checkpoints'][-1]['path'] and '/weights/length-'+name in state['checkpoint']
    if name=='start':assert state==initial()
    b=prepare_backend(name,plan)
    ok=False
    try:
        status('restoring_optimizer',arm=name,checkpoint=state['checkpoint'],groups=state['groups'])
        info=await b.connect(state['checkpoint'])
        save(folder/'clients'/(b.training.model_id.replace(':','-')+'.json'),info)
        sampler=await snapshot(b)
        if name in ARMS and state['groups']<GROUPS:
            sampler=await train(b,plan,cases,name,state,sampler)
        assert name=='start' or state['groups']==GROUPS
        await evaluate(b,cases,plan,name,state['checkpoint'],sampler)
        ok=True
    finally:
        await b.close(ok)
    pin(folder/'finished.json',dict(groups=state['groups'],updates=state['updates'],checkpoint=state['checkpoint']))

async def run(plan,cases):
    # Hold off until the original trainer has released its own file lock.
    with (OLD/'run.lock').open('r') as original_lock:
        while True:
            if (ROOT/'STOP').exists():raise RuntimeError('Stopped by request')
            try:
                fcntl.flock(original_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                fcntl.flock(original_lock,fcntl.LOCK_UN)
                break
            except BlockingIOError:
                p=read(OLD/'progress.json')
                status('queued',waiting_for=SRC.name,original_phase=p['phase'],
                       original_updates=p.get('updates',read(OLD/'resume.json')['updates']),original_group=p.get('group'))
                await asyncio.sleep(90)
    for name in (*ARMS,'start'):
        folder=OUT/name
        if (folder/'finished.json').exists():continue
        retries=0
        while True:
            if (ROOT/'STOP').exists():raise RuntimeError('Stopped by request')
            try:
                await run_stage(name,plan,cases)
                break
            except (parent.LikelihoodMismatch,TimeoutError,tinker.TinkerError) as e:
                recoverable=isinstance(e,(parent.LikelihoodMismatch,TimeoutError,tinker.APIConnectionError,
                   tinker.RateLimitError,tinker.InternalServerError)) or 'expired due to lack of heartbeat activity' in str(e)
                retries+=1
                save(folder/f'interruption-{time.time_ns()}.json',dict(error=type(e).__name__,retry=retries,
                    likelihood_audit=getattr(e,'audits',None)))
                if retries>4 or not recoverable:raise
                status('recovering',arm=name,error=type(e).__name__,retry=retries)
                await asyncio.sleep(min(300,60*retries))
    report=compare(OUT)
    save(OUT/'report.json',report)
    status('complete',decision=report['decision'])

def main():
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'report.json').exists():return
        plan,cases=preflight()
        if sys.argv[1:]==['--check']:
            print('Verified plan and all original prompts',digest(ROOT/'plan.json'))
            return
        if sys.argv[1:]!=['--run']:raise SystemExit('Use --check or --run')
        try:asyncio.run(run(plan,cases))
        except BaseException as exc:
            status('interrupted',error=type(exc).__name__)
            raise
if __name__=='__main__':main()
