"""Check matched inputs, rescore legal actions and pick the request cap."""
from shared import *
import statistics as st,math
from sweep import ORDER,OUT,prepare
def validate():
    raw_report=read(OUT/'report.json')
    assert raw_report['complete'] and raw_report['requests']==512
    b,blocks,state=prepare()
    assert raw_report['checkpoint']==state['checkpoint']
    plan=read(OUT/'plan.json')
    assert plan['order']==ORDER
    totals={};all_seeds=set()
    for i,block in enumerate(blocks):
        for j,meta,*_ in block:
            assert meta['seed'] not in all_seeds
            all_seeds.add(meta['seed'])
    for c in (8,16,32,64):
        done=[];dt=0.;events=Counter();rates=[]
        for i,block in enumerate(blocks):
            folder=OUT/f'block-{i}-c{c}'
            a=read(folder/'summary.json')
            assert a['client_peak']==c and a['n']==len(block)==len(a['rows'])==64
            assert a['seconds']>=max(u['end'] for u in a['rows'])
            events.update(a['sdk_events']);dt+=a['seconds']
            valid=0;tokens=0
            for job,x in zip(block,a['rows'],strict=True):
                j,meta,prompt,params,parser,obs=job
                d=folder/f'{j:02d}'
                assert x==read(d/'timing.json') and x['i']==j
                assert all(x[k]==v for k,v in meta.items())
                assert x['seed']==params.seed and x['request_sha256']==digest(OUT/f'inputs-{i}'/f'{j:02d}.json.gz')
                raw=provider.read_trace(d/'raw.json.gz')
                assert len(raw['sequences'])==1
                seq=raw['sequences'][0]
                assert len(seq['tokens'])==x['output']==len(seq['logprobs'])
                assert x['cutoff']==(seq['stop_reason']=='length')
                assert all(math.isfinite(v) for v in seq['logprobs'])
                ok=False
                if not x['cutoff']:
                    try:
                        answer,_=provider.final_text(parser,seq['tokens'])
                        a0=provider.parse(answer)
                        ok=(set(a0)=={'action','compound_id','rationale'} and a0['action']=='assay' and
                            type(a0['compound_id']) is int and a0['compound_id'] in {a['compound_id'] for a in obs['available_choices']})
                    except (InvalidAction,ValueError,TypeError,KeyError):pass
                done.append(dict(x,valid=ok))
                valid+=ok;tokens+=len(seq['tokens'])
            assert tokens==a['tokens']
            rates.append(dict(valid_per_hour=valid*3600/a['seconds'],tps=tokens/a['seconds']))
        totals[str(c)]=dict(valid=sum(x['valid'] for x in done),seconds=dt,cutoffs=sum(x['cutoff'] for x in done),
             tokens=sum(x['output'] for x in done),valid_per_hour=sum(x['valid'] for x in done)*3600/dt,
             tps=sum(x['output'] for x in done)/dt,median_s=st.median(x['seconds'] for x in done),
             p95_s=sorted(x['seconds'] for x in done)[math.ceil(.95*len(done))-1],
             peak=c,mean_active=sum(x['seconds'] for x in done)/dt,sdk_events=dict(events),passes=rates)
    best=max(x['valid_per_hour'] for x in totals.values())
    assert best>0
    selected=min(int(k) for k,v in totals.items() if v['valid_per_hour']>=.95*best)
    cap=16 if totals['16']['valid_per_hour']>totals['8']['valid_per_hour']*1.05 else 8
    r=dict(checkpoint=state['checkpoint'],table=totals,requests=512,matched_inputs=128,selected=selected,
        pilot_cap=cap,plan=digest(OUT/'plan.json'),report=digest(OUT/'report.json'),verification=digest(__file__),
        selection='Smallest concurrency within 5% of peak valid throughput. Two rollout groups for the pilot, 16 slots if over 5% faster than 8, otherwise 8.')
    pin(OUT/'verified.json',r);print(json.dumps(r))
if __name__=='__main__':validate()
