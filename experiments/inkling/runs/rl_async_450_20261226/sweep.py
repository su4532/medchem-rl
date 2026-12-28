"""Matched one-decision sampling speed test. No optimizer calls."""
from shared import *
import math, statistics as st
OUT=ROOT/'sweep'
ORDER=[[8,32,64,16],[16,64,32,8]]
def jobs(b,cases,state,block):
    base=PREV/'results/sessions'/state['checkpoint'].split('/')[2].replace(':','-')
    result=[]; labels=[]
    for i,g in enumerate(range(454,462)):
        folder=base/f'group-{g:03d}'
        label=read(folder/'metrics.json')['target'];labels.append(label)
        row,graph=cases[label]
        for j in range(8):
            d=folder/f'sample-{j:02d}'
            n=read(d/'result.json')['turns']
            k=int(n*(((j+i*3)%8)+(.25 if block==0 else .75))/8)
            ep=parent.Episode(row,graph);fb=[];rejected=0
            for u in range(k):
                rec=provider.read_trace(d/f'turn-{u:03d}.json.gz')
                fb,rejected=provider.advance(ep,rec,fb,rejected)
            assert not ep.terminal
            obs=provider.observation(ep,fb,b.config['contract'])
            msgs,prompt,parser=parent.render(b.renderer,obs,b.config)
            old=provider.read_trace(d/f'request-{k:03d}.json.gz')
            assert msgs==old['messages'] and old['prompt']==prompt.model_dump(mode='json')
            seed=831440000+block*1000+8*j+i
            cfg=dict(old['sampling_params'],seed=seed)
            params=tinker.SamplingParams(**cfg)
            assert params.max_tokens==16384 and params.temperature==1 and params.top_p==1 and params.top_k==-1
            req=dict(messages=msgs,prompt=old['prompt'],sampling_params=cfg)
            p=OUT/f'inputs-{block}'/f'{8*j+i:02d}.json.gz'
            p.parent.mkdir(exist_ok=True,parents=True)
            if p.exists():assert provider.read_trace(p)==req
            else:provider.save_trace(p,req)
            result.append((8*j+i,dict(target=label,source_group=g,lane=j,turn=k,input_tokens=prompt.length,seed=seed,request_sha256=digest(p)),prompt,params,parser,obs))
    assert set(labels)==set(cases)
    return sorted(result)
def prepare():
    b,cases,state=setup(OUT,'450 sampler concurrency sweep')
    blocks=[jobs(b,cases,state,i) for i in range(2)]
    pin(OUT/'plan.json',dict(origin=state['checkpoint'],order=ORDER,config=b.config,inputs=[[j[1] for j in block] for block in blocks],
           source=digest(__file__),shared=digest(ROOT/'shared.py'),warmup=8))
    return b,blocks,state
async def run_batch(b,sampler,monitor,block,cap,directory,warm=False):
    sem=asyncio.Semaphore(cap)
    before=monitor.counts.copy();active=peak=0
    event(OUT,'sampling',block=directory.name,concurrency=cap,n=len(block))
    start=time.perf_counter()
    async def call(job):
        nonlocal active,peak
        j,meta,prompt,params,parser,obs=job
        if warm:params=tinker.SamplingParams(**dict(params.model_dump(mode='json'),seed=830008000+j,max_tokens=32))
        async with sem:
            assert not (ROOT/'STOP').exists()
            d=directory/f'{j:02d}'
            t0=time.perf_counter()
            active+=1;peak=max(peak,active)
            try:response=await sampler.sample(prompt=prompt,num_samples=1,sampling_params=params)
            finally:active-=1
            t1=time.perf_counter()
        raw=provider.sample_json(response)
        d.mkdir(exist_ok=True,parents=True)
        provider.save_trace(d/'raw.json.gz',raw)
        tokens=raw['sequences'][0]['tokens']
        seq=raw['sequences'][0]
        assert 0<len(tokens)<=params.max_tokens and len(tokens)==len(seq['logprobs'])
        assert seq['stop_reason'] in ('stop','length')
        ok=False
        if not warm and seq['stop_reason']=='stop':
            try:
                text,_=provider.final_text(parser,tokens)
                action=provider.parse(text)
                ok=action.get('action')=='assay' and action.get('compound_id') in {a['compound_id'] for a in obs['available_choices']}
            except (InvalidAction,TypeError,ValueError,KeyError):pass
        row=dict(i=j,**dict(meta,seed=params.seed),seconds=t1-t0,begin=t0-start,end=t1-start,
             cached=raw.get('prompt_cache_hit_tokens'),output=len(tokens),valid=ok,cutoff=seq['stop_reason']=='length')
        save(d/'timing.json',row)
        return row
    rows=await asyncio.gather(*(call(job) for job in block),return_exceptions=True)
    for x in rows:
        if isinstance(x,BaseException):raise x
    elapsed=time.perf_counter()-start
    assert peak==cap and len(rows)==len(block)
    eventcounts=dict(monitor.counts-before)
    result=dict(concurrency=cap,n=len(rows),seconds=elapsed,client_peak=peak,tokens=sum(x['output'] for x in rows),
          valid=sum(x['valid'] for x in rows),cutoffs=sum(x['cutoff'] for x in rows),sdk_events=eventcounts,
          p50=st.median(x['seconds'] for x in rows),p95=sorted(x['seconds'] for x in rows)[math.ceil(.95*len(rows))-1],
          avg_active=sum(x['seconds'] for x in rows)/elapsed)
    result.update(tps=result['tokens']/elapsed,valid_per_hour=result['valid']*3600/elapsed)
    save(directory/'summary.json',dict(**result,rows=rows))
    event(OUT,'batch_done',block=directory.name,**result)
def summarize():
    table={}
    for cap in [8,16,32,64]:
        batches=[read(OUT/f'block-{i}-c{cap}/summary.json') for i in range(2)]
        rows=[x for batch in batches for x in batch['rows']]
        assert len(rows)==128
        for h,batch in enumerate(batches):
            assert [x['request_sha256'] for x in batch['rows']]==[x['request_sha256'] for x in read(OUT/'plan.json')['inputs'][h]]
        seconds=sum(x['seconds'] for x in batches)
        events=sum((Counter(x['sdk_events']) for x in batches),Counter())
        table[str(cap)]=dict(seconds=seconds,tokens_per_second=sum(x['output'] for x in rows)/seconds,
            valid_per_hour=3600*sum(x['valid'] for x in rows)/seconds,valid=sum(x['valid'] for x in rows),
            cutoffs=sum(x['cutoff'] for x in rows),median_s=st.median(x['seconds'] for x in rows),
            p95_s=sorted(x['seconds'] for x in rows)[math.ceil(.95*len(rows))-1],sdk_events=events,
            block_tps=[x['tps'] for x in batches],mean_active=sum(x['seconds'] for x in rows)/seconds)
    best=max(x['valid_per_hour'] for x in table.values())
    selected=min(int(k) for k,v in table.items() if v['valid_per_hour']>=.95*best)
    report=dict(complete=True,table=table,selected=selected,rule='Smallest concurrency within 5% of the highest pooled valid actions per hour',
             requests=512,checkpoint=read(OUT/'origin.json')['checkpoint'])
    save(OUT/'report.json',report);event(OUT,'done',selected=selected)
async def run():
    lock=locked()
    if (OUT/'report.json').exists():return
    b,blocks,state=prepare()
    monitor=Status();ok=False
    try:
        event(OUT,'loading_snapshot')
        sid=await connect(b,state,OUT)
        sampler=b.limit(await b.meter.wait(b.training.save_weights_and_get_sampling_client(kind='snapshot')))
        event(OUT,'ready',session=sid)
        stamp=str(time.time_ns())
        await run_batch(b,sampler,monitor,blocks[0][:8],8,OUT/('warmup-'+stamp),True)
        for i,order in enumerate(ORDER):
            for cap in order:
                d=OUT/f'block-{i}-c{cap}'
                if (d/'summary.json').exists():continue
                if d.exists():d.rename(d.with_name(d.name+'-interrupted-'+stamp))
                await run_batch(b,sampler,monitor,blocks[i],cap,d)
        summarize();ok=True
    finally:await b.close(ok)
if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        b,blocks,state=prepare();print('verified',len(blocks)*64,'saved decisions',state['updates'])
    elif sys.argv[1:]==['--run']:asyncio.run(run())
    else:raise ValueError('use --check or --run')
