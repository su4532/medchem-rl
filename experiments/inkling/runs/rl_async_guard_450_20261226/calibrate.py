"""Disposable checkpoint replay for determining limits. No sampling or durable optimizer writes."""
from drift import *
def prepare():
    b,cases,state=setup(CAL,'450 one-step drift calibration on frozen rollouts')
    assert digest(OLD/'pilot/plan.json')=='1202006a3b7de6398a61e5282cecfd70386ba4c5076d7e4b790aca90046efa1f'
    assert digest(OLD/'sweep/verified.json')=='570bfd9fd20d27dae733c73d2a27bf9429a9367c2fa0c32dd6ef67bfd64e8abb'
    prior=read(OLD/'pilot/plan.json')
    assert prior['origin']==state and digest(native.__file__)==prior['native']
    assert all(b.config[k]==prior['config'][k] for k in b.config if k not in ['target_updates','eval_checkpoints','display_name','max_groups'])
    root=OLD/'pilot/sessions/PRIVATE-train-0'
    sets={}
    for i,name in enumerate(['OX2R','DGAT2']):
        d=root/f'group-{i:02d}'
        lanes=[];scores=[]
        assert read(d/'start.json')['target']==name
        for j in range(8):
            folder=d/f'sample-{j:02d}'
            s=read(folder/'result.json')
            assert s['behavior_version']=='async450/update-450' and s['seed']==873450000+i*8+j and s['environment_id']==cases[name][0]['environment_id']
            lane=[provider.read_trace(folder/f'turn-{u:03d}.json.gz') for u in range(s['turns'])]
            evidence(folder,lane,s['behavior_version'],s['seed']);scores.append(s);lanes.append(lane)
        vals,c,a,metrics=t.training_credit(scores,lanes)
        assert c==read(d/'credit.json') and a==read(d/'applied.json')
        sets[name]=chunks(b,lanes,vals)
    samples=[];sp=OLD/'sweep';sv=read(sp/'verified.json')
    assert digest(sp/'plan.json')==sv['plan'] and sv['checkpoint']==state['checkpoint']
    for i,block in enumerate(read(sp/'plan.json')['inputs']):
        for j,row in enumerate(block):
            path=sp/f'inputs-{i}'/f'{j:02d}.json.gz'
            assert digest(path)==row['request_sha256']
            req=readreq=provider.read_trace(path)
            raw=provider.read_trace(sp/f'block-{i}-c8'/f'{j:02d}'/'raw.json.gz')['sequences'][0]
            ids=[k for ch in req['prompt']['chunks'] for k in ch['tokens']]
            assert req['sampling_params']['seed']==row['seed'] and len(ids)==row['input_tokens'] and row['target'] in cases
            # Zero advantages for forward-only scoring. The token mask is reconstructed from the prompt length.
            samples.append(dict(input_ids=ids,output_ids=raw['tokens'],sampling_logps=raw['logprobs'],probe=row['target']))
    assert len(samples)==128 and set(Counter(x['probe'] for x in samples).values())=={16}
    sets['probe']=[[(x,0.) for x,v in chunk] for chunk in chunks(b,[samples],[[1.]*len(samples)])]
    pin(CAL/'plan.json',dict(rule=RULE,origin=state['checkpoint'],source=digest(__file__),audit=digest(ROOT/'drift.py'),
        shared=digest(ROOT/'shared.py'),native=digest(native.__file__),cases=list(cases),
        records={k:sum(len(l) for l in v) for k,v in sets.items()},
        design='Before and after one OX2R update. Calibrate on active DGAT2 tokens and 8 strata of 16 saved decisions. Exclude the update batch from the reference set. No test data.'))
    return b,state,sets
async def run():
    lock=locked()
    if (CAL/'report.json').exists():return
    b,state,sets=prepare()
    ok=False
    try:
        sid=await connect(b,state,CAL)
        folder=CAL/'sessions'/sid.replace(':','-')
        save(folder/'origin.json',state)
        data={};probes={}
        for phase,order in [('before',['DGAT2','probe','OX2R']),('after',['DGAT2','probe','OX2R'])]:
            for name in order:
                backward=phase=='before' and name=='OX2R'
                key=phase+'_'+name
                event(CAL,'scoring',stage=key,chunks=len(sets[name]))
                result=await execute(b,sets[name],backward)
                save(folder/(key+'.json'),result)
                a=result['audits']
                if phase=='before':guard(0,result)
                data[key]=aggregate(a)
                if name=='probe':
                    probes[phase]={label:aggregate([x for x in a if x['label']==label]) for label in sorted({x['label'] for x in a})}
                event(CAL,'scored',stage=key,**data[key])
                if backward:
                    opt=await step(b)
                    save(folder/'optimizer.json',opt.model_dump(mode='json'))
        bounds=limits([data['after_DGAT2'],*probes['after'].values()])
        report=dict(session=sid,checkpoint=state['checkpoint'],plan=digest(CAL/'plan.json'),metrics=data,probe=probes,
            rule=RULE,bounds=bounds,gradient=opt.metrics['unclipped_grad_l2:mean'],
            eligible=all(data['after_DGAT2'][k]<=v for k,v in bounds.items()))
        save(CAL/'report.json',report)
        event(CAL,'complete',bounds=bounds,eligible=report['eligible'])
        ok=True
    finally:await close(b,ok,CAL)
if __name__=='__main__':
    if sys.argv[1:]==['--check']:prepare();print('verified',read(CAL/'plan.json')['records'])
    elif sys.argv[1:]==['--run']:asyncio.run(run())
    else:raise ValueError('use --check or --run')
