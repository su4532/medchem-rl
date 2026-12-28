"""Eight training groups, two rollout producers, one serialized native PPO learner."""
from drift import *
from collections import deque
from statistics import mean,median
import native, math, subprocess
PILOT=ROOT/'pilot'
SWEEP=OLD/'sweep'
SEED=873460000
N=8
DEPTH=2
def setup_pilot(report,out=PILOT):
    b,cases,start=setup(out,'One-step PPO drift guard retry from 450')
    assert start['checkpoint']==report['checkpoint'] and report['pilot_cap'] in [8,16]
    cal=read(CAL/'report.json')
    cp=read(CAL/'plan.json')
    assert cal['eligible'] and cal['checkpoint']==start['checkpoint'] and cal['plan']==digest(CAL/'plan.json')
    assert cp['audit']==digest(ROOT/'drift.py') and cp['native']==digest(native.__file__) and cp['rule']==cal['rule']==RULE
    assert cp['source']==digest(ROOT/'calibrate.py') and cp['shared']==digest(ROOT/'shared.py')
    assert cal['bounds']==limits([cal['metrics']['after_DGAT2'],*cal['probe']['after'].values()])
    assert report['pilot_cap']==16
    b.bounds=cal['bounds']
    cap=report['pilot_cap']
    b.semaphore=asyncio.Semaphore(cap)
    cfg=b.config
    cfg.update(target_updates=450+N,eval_checkpoints=[],max_groups=N)
    targets=list(cases)
    order=[targets[(start['groups']+i)%8] for i in range(N)]
    assert len(set(order))==8
    plan=dict(origin=start,probe_selected=report['selected'],max_active_requests=cap,
           group_order=order,group_seed0=SEED,groups=N,rollout_producers=DEPTH,
           optimizer_clients=1,pipeline_depth=4,backlog_max_policy_lag=1,
           commit_order='FIFO, no speed-based selection',assay_budget_percent=20,
           config=cfg,source=digest(__file__),shared=digest(ROOT/'shared.py'),
           native=digest(native.__file__),training_credit=digest(t.__file__),cost=digest(t.cost.__file__),
           calibration=digest(CAL/'report.json'),bounds=b.bounds,rule=RULE,
           policy='Frozen group snapshots. Same-version strict checks. Lag one uses full-batch KL and outside-ratio fraction before the optimizer. Reject other lags.')
    pin(out/'plan.json',plan)
    return b,cases,plan

def validate_lag(learner,behavior,traces,scores):
    if learner-behavior not in (0,1):raise native.PolicyVersionMismatch('Only lag zero or one is permitted')
    expected=f'lagguard450/update-{behavior}'
    if len(scores)!=8 or len(traces)!=8 or any(x['behavior_version']!=expected for x in scores):
        raise native.PolicyVersionMismatch('Batch version mismatch')
    if any(not lane or any(x['behavior_version']!=expected for x in lane) for lane in traces):
        raise native.PolicyVersionMismatch('Turn version mismatch')

async def bounded_update(b,cfg,learner,behavior,scores,traces,advantages,path):
    validate_lag(learner,behavior,traces,scores)
    lag=learner-behavior
    active=chunks(b,traces,advantages)
    details=None
    try:
        details=await execute(b,active,True)
        save(path/'native-ppo.json',details)
        audit=guard(lag,details,b.bounds)
    except (native.LikelihoodMismatch,ValueError) as exc:
        save(path/'reject.json',dict(error=str(exc),behavior=behavior,learner=learner,
             stats=aggregate(details['audits']) if details else None,bounds=b.bounds))
        raise
    opt=await step(b)
    save(path/'optimizer.json',opt.model_dump(mode='json'))
    return dict(**audit,gradient_norm=opt.metrics['unclipped_grad_l2:mean'],loss=details['loss_sum'],chunks=len(active))

class MeteredSampler:
    def __init__(self,client,counts):
        self.client=client;self.c=counts
    async def sample(self,**kwargs):
        self.c['inflight']+=1
        self.c['peak']=max(self.c['peak'],self.c['inflight'])
        self.c['requests']+=1
        try:return await self.client.sample(**kwargs)
        finally:self.c['inflight']-=1

async def run_loop(b,cases,plan,out,monitor,simulation=False):
    statefile=out/'resume.json'
    if not statefile.exists():save(statefile,dict(checkpoint=plan['origin']['checkpoint'],index=0,updates=450,committed=[]))
    state=read(statefile)
    first=state['index']; current=state['updates'];cfg=b.config
    assert len(state['committed'])==first and 0<=first<=N and 450<=current<=450+first
    if current==450:assert state['checkpoint']==plan['origin']['checkpoint']
    else:assert state['checkpoint'].endswith('/weights/lagguard450-%03d'%current)
    if first==N:return finish(state,out,plan)
    sid=await connect(b,state,out)
    root=out/'sessions'/sid.replace(':','-')
    root.mkdir(parents=True,exist_ok=False)
    save(root/'start.json',dict(session=sid,source=state,at=time.time()))
    pending=deque()
    counts=Counter()
    async def publish():
        snapshot=await b.meter.wait(b.training.save_weights_and_get_sampling_client(kind='snapshot'))
        return MeteredSampler(b.limit(snapshot),counts)
    async def collect(index,version,client):
        name=plan['group_order'][index]
        row,graph=cases[name]
        path=root/f'group-{index:02d}'
        seeds=list(range(SEED+index*8,SEED+index*8+8))
        tag=f'lagguard450/update-{version}'
        birth=time.time()
        save(path/'start.json',dict(at=birth,behavior_version=tag,session=sid,seeds=seeds,target=name))
        event(out,'sampling',index=index,target=name,version=version,session=sid)
        scores,traces=await b.batch(client,path,seeds,tag,row,graph)
        stop=time.time()
        if not simulation:
            for j,lane in enumerate(traces):
                await asyncio.to_thread(evidence,path/f'sample-{j:02d}',lane,tag,seeds[j])
        assert [s['seed'] for s in scores]==seeds and all(s['environment_id']==row['environment_id'] for s in scores)
        assert all(s['total_budget']==row['total_budget'] for s in scores)
        save(path/'sampled.json',dict(start=birth,end=stop,version=version))
        return path,scores,traces,birth,stop
    try:
        sampler=await publish()
        started=time.time()
        next_group=first
        def fill():
            nonlocal next_group
            while len(pending)<DEPTH and next_group<N:
                pending.append((next_group,current,asyncio.create_task(collect(next_group,current,sampler))))
                next_group+=1
        fill()
        while pending:
            index,version,task=pending.popleft()
            path,scores,lanes,birth,stop=await task
            consumed=time.time()
            assert index==state['index']
            validate_lag(current,version,lanes,scores)
            values,credit,audit,lens=t.training_credit(scores,lanes)
            save(path/'applied.json',audit);save(path/'credit.json',credit)
            metrics=t.score_summary(scores,lanes);metrics.update(lens)
            signal=any(v!=0 for lane in values for v in lane)
            before=current
            event(out,'learner',index=index,target=plan['group_order'][index],version=version,learner=current,lag=current-version,
                  pending=len(pending),inflight=counts['inflight'],signal=signal)
            train_start=time.time()
            if signal:
                metrics.update(await bounded_update(b,cfg,current,version,scores,lanes,values,path))
                current+=1
            end=time.time()
            # Save every two committed groups or at the end. Never prune prior experiments.
            durable=(index+1)%2==0 or index+1==N
            if durable and current!=read(statefile)['updates']:
                state['checkpoint']=await b.save_state(f'lagguard450-{current:03d}')
            if signal and next_group<N:sampler=await publish()
            fill()
            metrics.update(index=index,session=sid,target=plan['group_order'][index],learner_before=before,
                behavior=version,lag=before-version,updates=current,signal=signal,sample_start=birth,sample_end=stop,
                sample_seconds=stop-birth,queue_wait_seconds=consumed-stop,train_start=train_start,train_end=end,
                training_seconds=end-train_start,assays=sum(x['new_assays'] for x in scores),
                completed_at=time.time(),session_peak=counts['peak'],sdk_events=dict(monitor.counts))
            save(path/'metrics.json',metrics)
            state['committed'].append(str(path.relative_to(out)));state.update(index=index+1,updates=current)
            if durable:save(statefile,state)
            event(out,'committed',index=index,target=metrics['target'],updates=current,durable=read(statefile)['updates'],
                  lag=metrics['lag'],kl=metrics.get('kl'),outside=metrics.get('clipped_frac'),ppo_clipped=metrics.get('surrogate_clipped_frac'),peak=counts['peak'],recall=metrics['mean_recall_percent'],
                  cutoffs=metrics['cutoffs'],seconds=time.time()-started)
            del scores,lanes,task,values,audit,credit
        assert current==state['updates'] and counts['inflight']==0
        return finish(read(statefile),out,plan)
    finally:
        for _,_,task in pending:task.cancel()
        await asyncio.gather(*(x[2] for x in pending),return_exceptions=True)

def finish(state,out,plan):
    assert state['index']==N
    groups=[read(out/p/'metrics.json') for p in state['committed']]
    assert [g['target'] for g in groups]==plan['group_order']
    assert [g['index'] for g in groups]==list(range(N))
    assert sum(g['signal'] for g in groups)==state['updates']-450
    sessions=set(g['session'] for g in groups)
    seconds=sum(max(g['completed_at'] for g in groups if g['session']==sid)-min(g['sample_start'] for g in groups if g['session']==sid) for sid in sessions)
    overlap=sum(max(0,min(g['sample_end'],h['train_end'])-max(g['sample_start'],h['train_start'])) for h in groups for g in groups if g['session']==h['session'])
    acts=sum(x['assays'] for x in groups);tokens=sum(x['total_tokens'] for x in groups)
    steps=state['updates']-450
    report=dict(complete=True,checkpoint=state['checkpoint'],steps=steps,updates=state['updates'],groups=groups,rollouts=8*N,
        committed_session_seconds=seconds,overlap_seconds=overlap,lagged_steps=sum(x['lag']>0 and x['signal'] for x in groups),
        max_lag=max(x['lag'] for x in groups),peak_requests=max(x['session_peak'] for x in groups),
        updates_per_hour=3600*steps/seconds,rollouts_per_hour=8*N*3600/seconds,assays_per_hour=acts*3600/seconds,
        tokens_per_assay=tokens/acts if acts else None,macro_training_recall=mean(x['mean_recall_percent'] for x in groups),
        cutoffs=sum(x['cutoffs'] for x in groups),invalid_including_cutoffs=sum(x['invalid_actions'] for x in groups),
        max_clipped=max((x['clipped_frac'] for x in groups if x['signal']),default=0))
    save(out/'report.json',report)
    event(out,'complete',**{k:v for k,v in report.items() if k!='groups'})
    return report
async def main():
    lock=locked()
    if (PILOT/'report.json').exists():return
    assert not list(PILOT.glob('sessions/*/group-*/reject.json')), 'Review rejected batch first'
    sweep=read(SWEEP/'verified.json')
    assert digest(SWEEP/'verified.json')=='570bfd9fd20d27dae733c73d2a27bf9429a9367c2fa0c32dd6ef67bfd64e8abb' and sweep['report']==digest(SWEEP/'report.json')
    assert sweep['requests']==512 and sweep['matched_inputs']==128
    test=read(ROOT/'simulation.json')
    assert test['passed'] and all(digest(ROOT/name)==sha for name,sha in test['hashes'].items())
    assert test['calibration']==digest(CAL/'report.json')
    b,cases,plan=setup_pilot(sweep)
    monitor=Status();ok=False
    try:
        event(PILOT,'opening_trainer',cap=plan['max_active_requests'],depth=DEPTH)
        await run_loop(b,cases,plan,PILOT,monitor);ok=True
    except BaseException as exc:
        # The unsaved trainer is retired, including any gradients in flight.
        event(PILOT,'interrupted',reason=type(exc).__name__)
        raise
    finally:await close(b,ok,PILOT)
if __name__=='__main__':
    if sys.argv[1:]==['--run']:asyncio.run(main())
    else:raise ValueError('use --run')
