"""Two groups per PPO update, two batches in flight, one learner."""
from drift import *
import retention
from statistics import mean

BASELINE=ROOT.parent/'rl_async_guard_450_20261226'
REFERENCE=BASELINE/'pilot'
CALIBRATION=BASELINE/'calibration'
FILES=('pilot.py','shared.py','drift.py','verify.py','simulate.py','test_drift.py','test_repeat.py','repeat_cost.py','drift-pin.json','retention.py','run.sh')
DEPTH=2
PAIRS=4
CAP=32
GROUP_WEIGHT=0.5

def check_report(path):
    v=read(path/'verified.json')
    for name in ('plan.json','resume.json','report.json'):
        assert digest(path/name)==v['hashes'][name]
    return v

def prepare(stage,out):
    assert stage in (1,2)
    assert digest(REFERENCE/'verified.json')=='8acd96e0482eee322e4fff299b724286f471601b5ee0583e3243de7e306d0f3b'
    prior=check_report(REFERENCE)
    ref=read(REFERENCE/'plan.json')
    b,cases,initial=setup(out,f'Repeat40 async 32, two groups per step from 450, stage {stage}')
    assert prior['origin']==initial['checkpoint'] and ref['origin']==initial
    control=ROOT.parent/'rl_async32_450_20261227'
    assert digest(control/'drift.py')==digest(BASELINE/'drift.py')==read(CALIBRATION/'plan.json')['audit']
    assert digest(ROOT/'drift.py')==read(ROOT/'drift-pin.json')['sha256']
    assert digest(ROOT/'continuation.json')==digest(control/'continuation.json')
    assert digest(ROOT/'shared.py')==ref['shared'] and digest(native.__file__)==ref['native']
    assert digest(t.__file__)==ref['training_credit'] and digest(t.cost.__file__)==ref['cost']
    cal=read(CALIBRATION/'report.json')
    assert cal['eligible'] and digest(CALIBRATION/'report.json')==ref['calibration']
    assert cal['rule']==RULE==ref['rule'] and cal['checkpoint']==initial['checkpoint']
    assert cal['bounds']==ref['bounds']==limits([cal['metrics']['after_DGAT2'],*cal['probe']['after'].values()])
    b.bounds=cal['bounds']
    b.semaphore=asyncio.Semaphore(CAP)
    order=ref['group_order']
    assert len(order)==8 and set(order)==set(cases)
    origin=initial['checkpoint']
    start=450
    if stage==2:
        prev=ROOT/'stage1'
        verified=check_report(prev)
        assert verified['rollouts']==64 and verified['groups']==8 and verified['origin']==origin
        assert verified['steps']>0 and verified['lagged']>0
        assert read(prev/'plan.json')['sources']=={f:digest(ROOT/f) for f in FILES}
        origin=verified['checkpoint']
        start=read(prev/'resume.json')['updates']
        assert origin==read(prev/'resume.json')['checkpoint'] and start==450+verified['steps']
    b.config.update(target_updates=start+PAIRS,eval_checkpoints=[],max_groups=8)
    assert all(v==ref['config'][k] for k,v in b.config.items() if k not in ('display_name','target_updates'))
    plan=dict(stage=stage,origin=origin,start=start,group_order=order,group_seed0=ref['group_seed0']+64*(stage-1),
        groups=8,groups_per_update=2,rollout_producers=4,max_active_requests=CAP,optimizer_clients=1,
        pipeline_depth=4,backlog_max_policy_lag=1,assay_budget_percent=20,config=b.config,
        reference=digest(REFERENCE/'verified.json'),calibration=ref['calibration'],bounds=b.bounds,rule=RULE,
        sources={f:digest(ROOT/f) for f in FILES},group_weight=GROUP_WEIGHT,repetition=repeat_cost.RULE,
        policy='FIFO pairs with identical snapshots. Independent leave-one-out within each group of 8. Average two fixed-divisor group losses. Check each group and the aggregate before one optimizer request.')
    prev=read(control/f'stage{stage}'/'plan.json')
    assert all(plan[k]==prev[k] for k in prev if k not in ('origin','sources','config'))
    assert all(b.config[k]==prev['config'][k] for k in b.config if k!='display_name')
    if stage==1: assert plan['origin']==prev['origin']
    pin(out/'plan.json',plan)
    return b,cases,plan

POLICY_NAMESPACE = 'repeat40-450'

def tag(version):
    return f'{POLICY_NAMESPACE}/update-{version}'

def validate(current,behavior,batch):
    if current-behavior not in (0,1) or len(batch)!=2:
        raise native.PolicyVersionMismatch('Two groups with lag zero or one required')
    for item in batch:
        scores=item['scores']
        lanes=item['lanes']
        if len(scores)!=8 or len(lanes)!=8 or any(not lane for lane in lanes):
            raise ValueError('Incomplete group')
        if any(s['behavior_version']!=tag(behavior) for s in scores) or any(
                r['behavior_version']!=tag(behavior) for lane in lanes for r in lane):
            raise native.PolicyVersionMismatch('Mixed snapshots')
        if [s['seed'] for s in scores]!=item['seeds'] or any(s['environment_id']!=item['env'] for s in scores):
            raise ValueError('Group attribution mismatch')
    if len(set(i['env'] for i in batch))!=2 or len(set(s for i in batch for s in i['seeds']))!=16:
        raise ValueError('Duplicate group or seeds')

def group_credit(item):
    values,credit,audit,lens=t.training_credit(item['scores'],item['lanes'])
    # Retain unscaled rewards and LOO advantages for exact replay.
    scaled,repeats,metrics=repeat_cost.apply(item['scores'],item['lanes'],values,audit,GROUP_WEIGHT)
    return scaled,credit,audit,dict(lens,**metrics),repeats

def diagnostics(details,counts,lag,bounds):
    assert len(counts)==2 and sum(counts)==len(details['audits'])
    rows=[]
    offset=0
    for n in counts:
        section=details['audits'][offset:offset+n]
        rows.append(guard(lag,dict(audits=section,loss_sum=details['loss_sum']),bounds) if n else {})
        offset+=n
    return rows,guard(lag,details,bounds)

async def update(b,batch,current,behavior,path):
    try:
        validate(current,behavior,batch)
        sizes=[]
        pieces=[]
        for item in batch:
            vals,credit,audit,lens,repeats=group_credit(item)
            d=item['folder']
            save(d/'credit.json',credit)
            save(d/'applied.json',audit)
            save(d/'repetitions.json',repeats)
            item['metrics'].update(lens)
            active=sum(x!=0 for a in vals for x in a)
            sizes.append(active)
            item['metrics']['signal']=bool(active)
            if active:
                pieces.extend(chunks(b,item['lanes'],vals))
        if not pieces:
            return dict(signal=False,records_per_group=sizes)
        # Preserve each group's order and chunk boundaries within a single gradient stream.
        details=await execute(b,pieces,True)
        save(path/'native-ppo.json',details)
        rows,full=diagnostics(details,sizes,current-behavior,b.bounds)
        for item,row in zip(batch,rows,strict=True):
            item['metrics'].update(row)
    except (ValueError,AssertionError,native.LikelihoodMismatch) as exc:
        save(path/'reject.json',dict(reason=type(exc).__name__,error=str(exc)[:180],learner=current,
              behavior=behavior,bounds=b.bounds))
        raise
    if (ROOT/'STOP').exists():raise RuntimeError('Stopped before optimizer step')
    opt=await step(b)
    save(path/'optimizer.json',opt.model_dump(mode='json'))
    return dict(signal=True,**full,records_per_group=sizes,gradient_norm=opt.metrics['unclipped_grad_l2:mean'],
                loss=details['loss_sum'],chunks=len(pieces))

class Counted:
    def __init__(self,client,c):
        self.client=client
        self.c=c
    async def sample(self,**kw):
        self.c['active']+=1
        self.c['peak']=max(self.c['active'],self.c['peak'])
        try:
            assert self.c['active']<=CAP
            return await self.client.sample(**kw)
        finally:
            self.c['active']-=1

async def run(b,cases,plan,out,monitor,simulation=False,retire=retention.retire):
    limit=plan['config']['target_updates']
    pairs=plan['groups']//2
    resume=out/'resume.json'
    if not resume.exists():
        save(resume,dict(index=0,committed=[],updates=plan['start'],checkpoint=plan['origin']))
    state=read(resume)
    first=state['index']
    current=state['updates']
    assert first==len(state['committed']) and 0<=first<=pairs
    assert plan['start']<=current<=min(limit,plan['start']+first)
    if current==plan['start']:
        assert state['checkpoint']==plan['origin']
    else:
        assert state['checkpoint'].endswith(f'/weights/repeat40-s{plan["stage"]}-{current}')
        assert any(x['path']==state['checkpoint'] and not x['deleted'] for x in read(out/'owned-checkpoints.json'))
    if first==pairs or current==limit:
        return finish(out,plan,state)
    sid=await connect(b,state,out)
    root=out/'sessions'/sid.replace(':','-')
    assert not root.exists()
    save(root/'start.json',dict(session=sid,source=state,at=time.time()))
    c=Counter()
    pending=deque()

    async def publish():
        snapshot=await b.meter.wait(b.training.save_weights_and_get_sampling_client(kind='snapshot'))
        return Counted(b.limit(snapshot),c)

    async def collect(i,version,sampler):
        label=plan['group_order'][i]
        row,graph=cases[label]
        folder=root/f'pair-{i//2:02d}'/f'group-{i:02d}'
        seeds=[plan['group_seed0']+8*i+j for j in range(8)]
        start=time.time()
        save(folder/'start.json',dict(at=start,behavior_version=tag(version),session=sid,seeds=seeds,target=label))
        event(out,'sampling',index=i,target=label,version=version,session=sid)
        scores,lanes=await b.batch(sampler,folder,seeds,tag(version),row,graph)
        end=time.time()
        if not simulation:
            for j,lane in enumerate(lanes):
                await asyncio.to_thread(evidence,folder/f'sample-{j:02d}',lane,tag(version),seeds[j])
        assert all(s['total_budget']==row['total_budget'] for s in scores)
        m=t.score_summary(scores,lanes)
        m.update(index=i,target=label,session=sid,behavior=version,sample_start=start,sample_end=end,
                 assays=sum(s['new_assays'] for s in scores))
        save(folder/'sampled.json',dict(start=start,end=end,version=version))
        return dict(folder=folder,scores=scores,lanes=lanes,seeds=seeds,env=row['environment_id'],metrics=m)
    try:
        next_pair=first
        sampler=await publish()
        def fill():
            nonlocal next_pair
            while len(pending)<DEPTH and next_pair<pairs and current+len(pending)<limit:
                jobs=[asyncio.create_task(collect(i,current,sampler)) for i in (next_pair*2,next_pair*2+1)]
                pending.append((next_pair,current,jobs))
                next_pair+=1
        fill()
        while pending:
            if (ROOT/'STOP').exists():raise RuntimeError('Stopped')
            index,behavior,jobs=pending[0]
            assert index==state['index']
            batch=await asyncio.gather(*jobs)
            pending.popleft()
            path=root/f'pair-{index:02d}'
            before=current
            event(out,'learner',pair=index,learner=before,behavior=behavior,lag=before-behavior,
                  inflight=c['active'],peak=c['peak'])
            start=time.time()
            result=await update(b,batch,current,behavior,path)
            end=time.time()
            if result['signal']:
                current+=1
                state['checkpoint']=await b.save_state(f'repeat40-s{plan["stage"]}-{current}')
                if next_pair<pairs and current+len(pending)<limit:
                    sampler=await publish()
            groups=[]
            for item in batch:
                m=item['metrics']
                m.update(learner_before=before,lag=before-behavior,updates=current)
                save(item['folder']/'metrics.json',m)
                groups.append(m)
            del item
            metrics=dict(index=index,session=sid,groups=groups,behavior=behavior,learner_before=before,
                lag=before-behavior,updates=current,checkpoint=state['checkpoint'],train_start=start,
                train_end=end,training_seconds=end-start,completed_at=time.time(),session_peak=c['peak'],
                sdk_events=dict(monitor.counts),**result)
            save(path/'metrics.json',metrics)
            state['committed'].append(str(path.relative_to(out)))
            state.update(index=index+1,updates=current)
            save(resume,state)
            if not simulation and result['signal'] and retire is not None:
                await retire(out,state,b)
            event(out,'committed',pair=index,updates=current,lag=before-behavior,signal=result['signal'],
                kl=result.get('kl'),outside=result.get('clipped_frac'),ppo_clipped=result.get('surrogate_clipped_frac'),
                gradient=result.get('gradient_norm'),peak=c['peak'],recall=mean(m['mean_recall_percent'] for m in groups),
                cutoffs=sum(m['cutoffs'] for m in groups))
            fill()
            del batch,jobs
        return finish(out,plan,state)
    finally:
        tasks=[j for _,_,jobs in pending for j in jobs]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)

def measure_session(pairs):
    groups=[g for p in pairs for g in p['groups']]
    seconds=overlap=0.
    for sid in {p['session'] for p in pairs}:
        steps=[p for p in pairs if p['session']==sid]
        intervals=sorted((g['sample_start'],g['sample_end']) for g in groups if g['session']==sid)
        seconds+=max(p['completed_at'] for p in steps)-intervals[0][0]
        merged=[]
        for start,end in intervals:
            if merged and start<=merged[-1][1]:
                merged[-1][1]=max(merged[-1][1],end)
            else:
                merged.append([start,end])
        overlap+=sum(max(0.,min(e,p['train_end'])-max(a,p['train_start'])) for a,e in merged for p in steps)
    return seconds,overlap

def summarize(out,plan,state):
    pairs=[read(out/rel/'metrics.json') for rel in state['committed']]
    groups=[g for p in pairs for g in p['groups']]
    steps=state['updates']-plan['start']
    assert sum(p['signal'] for p in pairs)==steps
    dt,overlap=measure_session(pairs)
    acts=sum(g['assays'] for g in groups)
    tokens=sum(g['total_tokens'] for g in groups)
    n=sum(g['n'] for g in groups)
    return dict(complete=True,checkpoint=state['checkpoint'],steps=steps,updates=state['updates'],groups=groups,
        pairs=[{k:v for k,v in p.items() if k!='groups'} for p in pairs],rollouts=n,
        committed_session_seconds=dt,overlap_seconds=overlap,lagged_steps=sum(p['lag']>0 and p['signal'] for p in pairs),
        max_lag=max(p['lag'] for p in pairs),peak_requests=max(p['session_peak'] for p in pairs),
        updates_per_hour=3600*steps/dt,rollouts_per_hour=3600*n/dt,assays_per_hour=3600*acts/dt,
        tokens_per_assay=tokens/acts if acts else None,macro_training_recall=mean(g['mean_recall_percent'] for g in groups),
        cutoffs=sum(g['cutoffs'] for g in groups),invalid_including_cutoffs=sum(g['invalid_actions'] for g in groups))

def finish(out,plan,state):
    report=summarize(out,plan,state)
    pin(out/'report.json',report)
    event(out,'complete',**{k:v for k,v in report.items() if k not in ('groups','pairs')})
    return report

async def main(stage):
    lock=locked()
    out=ROOT/f'stage{stage}'
    if (out/'report.json').exists():
        return
    assert not list(out.rglob('reject.json')), 'A rejected update requires review'
    test=read(ROOT/'simulation.json')
    assert test['passed'] and test['sources']=={f:digest(ROOT/f) for f in FILES}
    b,cases,plan=prepare(stage,out)
    monitor=Status()
    ok=False
    try:
        event(out,'opening_trainer',stage=stage,cap=CAP,start=plan['start'])
        await run(b,cases,plan,out,monitor)
        ok=True
    except BaseException as exc:
        event(out,'interrupted',reason=type(exc).__name__)
        raise
    finally:
        await close(b,ok,out)

if __name__=='__main__':
    assert sys.argv[1:] in (['--stage','1'],['--stage','2'])
    asyncio.run(main(int(sys.argv[2])))
