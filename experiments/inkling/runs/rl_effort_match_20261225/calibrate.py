"""Use saved training states, zero held-out queries, zero reward-based selection."""
from setup_eval import *
import statistics

def histories(plan):
    items=[]
    for n,label in enumerate(plan['train']):
        data=OLD/'evaluation/base'/label
        for q in range(4):
            ep=read(data/f'sample-{q:02d}'/'result.json')
            k=round((q+.5)*ep['turns']/4-.5)
            fp=data/f'sample-{q:02d}'/f'turn-{k:03d}.json.gz'
            rec=provider.read_trace(fp)
            assert rec['observation']['measurements_remaining']>0
            items.append((n*4+q,label,q,rec,fp))
    return items

async def probe(name,eff,sampler,plan,items):
    b=backend(eff)
    folder=OUT/'calibration'/name/f'{eff:.2f}'
    folder.mkdir(exist_ok=True,parents=True)
    limited=b.limit(sampler)
    async def one(i,label,q,r,fp):
        path=folder/f'{i:02d}'
        path.mkdir(exist_ok=True)
        msg,prompt=check_wire(b,r['observation'],r)
        par=tinker.SamplingParams(max_tokens=16384,temperature=1.,top_p=1.,top_k=-1,
               stop=b.renderer.stop(),seed=894100000+i)
        pin(path/'request.json',dict(source=str(fp.relative_to(SRC)),source_sha=digest(fp),policy=POLICIES[name],
            prompt=prompt.to_ints(),params=par.model_dump(mode='json'),effort=eff))
        raw=path/'raw.json.gz'
        if not raw.exists():
            async with b.semaphore:
                res=await limited.sample(prompt=prompt,num_samples=1,sampling_params=par)
            provider.save_trace(raw,provider.sample_json(res))
        seq=provider.read_trace(raw)['sequences'][0]
        assert seq['stop_reason'] in ['stop','length']
        row=dict(i=i,label=label,quartile=q,generated=len(seq['tokens']),cutoff=seq['stop_reason']=='length',
                 prompt_tokens=len(prompt.to_ints()),reference_length=len(r['output_ids']))
        pin(path/'count.json',row)
        return row
    status('calibrating',policy=name,effort=eff,n=len(items))
    tasks=await asyncio.gather(*(one(*t) for t in items),return_exceptions=True)
    for a in tasks:
        if isinstance(a,BaseException): raise a
    target=plan['reference_tokens']['ppo' if name=='base' else 'base']
    # Project output at the registered assay horizons. Treat late cutoffs as
    # absorbing instead of crediting generation after termination.
    projected=[]
    for N in plan['assays'].values():
        live=1.; total=0.
        for i in range(N):
            q=min(3,int(4*(i+.5)/N))
            rows=[a for a in tasks if a['quartile']==q]
            total+=live*statistics.mean(a['generated'] for a in rows)
            live*=1-statistics.mean(a['cutoff'] for a in rows)
        projected.append(total)
    pred=statistics.mean(projected)
    result=dict(effort=eff,generated=sum(a['generated'] for a in tasks),n=len(tasks),
        cutoffs=sum(a['cutoff'] for a in tasks),target=target,projected=pred,relative_gap=pred/target-1)
    pin(folder/'summary.json',result)
    status('calibrated',policy=name,**result)
    return result

async def run():
    plan,_=setup()
    items=histories(plan)
    for name,eff in [('base',.9),('ppo',.01)]:
        dest=OUT/'calibration'/name/'choice.json'
        if dest.exists():continue
        async with client(name) as sampler:
            a=await probe(name,eff,sampler,plan,items)
            trials=[a]
            if abs(a['relative_gap'])>plan['match_tolerance']:
                if name=='base':
                    if a['relative_gap']<0:
                        e2=.70 if a['cutoffs']>=3 else .99
                    else:
                        # Interpolate between the observed reference and the probe in log-output space.
                        b=plan['reference_tokens']['base']
                        e2=min(.85,max(.10,round(.05+(.90-.05)*math.log(a['target']/b)/math.log(a['projected']/b),2)))
                else:
                    e2=0. if a['relative_gap']>0 else .02
                trials.append(await probe(name,e2,sampler,plan,items))
            best=min(trials,key=lambda x:abs(x['relative_gap']))
            pin(dest,dict(policy=name,choice=best,trials=trials))
            status('picked',policy=name,**best)
    status('calibration_complete')
    save(OUT/'calibrated.json',{k:read(OUT/'calibration'/k/'choice.json') for k in POLICIES})

if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    with (OUT/'calibration.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1:]==['--check']:
            plan,cases=setup()
            assert len(histories(plan))==32
            print(plan['reference_tokens'])
        elif sys.argv[1:]==['--run']:asyncio.run(run())
        else:raise SystemExit('Choose --check or --run')
