"""One retry after a confirmed pre-answer terminal loop. Use --check, --run, or --replay."""
import asyncio, csv, dataclasses, fcntl, gzip, hashlib, json, os, sys, time
from pathlib import Path
from importlib.metadata import version
ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent/'external_acquisition_check.WwIhiV'
GUARDS = ROOT.parent/'research'/'inkling-repetition-3rlRe3'
sys.path[:0]=[str(SRC),str(GUARDS)]
from guard import CycleGuard
import matched as m
import tinker
assert Path.cwd()==SRC
O=SRC/'genentech'
read,load,pin=m.read,m.load,m.pin
DELTA=1000000
policies=('base','rl300')
arms=('real','hidden')
C=ROOT/'cache'
G=ROOT/'branches'
A=ROOT/'fixed'
FREE='thinkingmachines/Inkling-2-Mini:peft:65536:free'
tk=m.renderer.tokenizer

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def loop_reason(seq):
    # Inspect the suffix, not an earlier cycle that resolved on its own.
    if seq['stop_reason']!='length':return 0
    a=seq['tokens']
    if len(a)<256:return 0
    txt=tk.decode(a)
    if not txt.startswith('<|message_model|><|content_thinking|>') or '<|content_text|>' in txt:return 0
    # A period of at most 64 needs at most 512 tokens for an alert.
    for p in range(1,65):
        n=max(256,8*p)
        if len(a)>=n and a[-n:-p]==a[-n+p:]:
            assert CycleGuard().feed(a[-n:]) is not None
            return p
    return 0

def assess(raw,req,parser,h,arm):
    assert len(raw['sequences'])==1
    seq=raw['sequences'][0]
    ids=seq['tokens']
    assert 0<len(ids)<=m.MAX and seq['stop_reason'] in ('length','stop')
    if seq['stop_reason']=='length':assert len(ids)==m.MAX
    final=''
    if seq['stop_reason']=='stop':
        z=m.chat.MessageList.from_messages(parser.parse_tokens(ids).messages).to_openai_chat_dicts()
        final='\n'.join(x['content'] for x in z if x.get('role')=='assistant' and isinstance(x.get('content'),str) and x['content'].strip())
    selected,count=m.select(final,h,arm,req['messages'])
    return dict(summary=m.stats(h+[selected]),selected=selected,raw_count=count,stop=seq['stop_reason'],
                tokens=len(ids),final=final,period=loop_reason(seq))

def request(model,arm,h,retry=False):
    msgs,parser,prompt,params=m.prep(arm,h)
    if retry:params=params.model_copy(update={'seed':params.seed+DELTA})
    req=dict(model=m.STATE if model=='rl300' else FREE,messages=msgs,prompt=prompt.model_dump(mode='json'),params=params.model_dump(mode='json'))
    return req,parser,prompt,params

def name(folder,k,tag):return folder/f'{k:02}-{tag}.json.gz'

def check():
    m.check()
    cfg=read(O/'plan.json')
    assert cfg['base']==FREE==m.FREE and cfg['trained']==m.STATE
    assert cfg['script']==m.digest(SRC/'matched.py') and cfg['input']==m.digest(SRC/'screen-1985.json')
    assert cfg['context']==m.digest(SRC/'context-1985.json') and cfg['package']==m.digest(m.wheel)
    assert all(m.digest(SRC/f)==v for f,v in cfg['reference'].items())
    assert (cfg['tinker'],cfg['renderer'])==(version('tinker'),version('tml-renderers'))
    prefix=[200001,200008]
    assert tk.decode(prefix)=='<|message_model|><|content_thinking|>'
    for ids,expected in [(prefix+[33]*255,0),(prefix+[33]*256,1),(prefix+list(range(64))*8,64),
                         (prefix+[33]*300+[34],0),(prefix+list(range(65))*10,0),(prefix+[1,2]*128,2)]:
        assert loop_reason(dict(tokens=ids,stop_reason='length'))==expected
        assert loop_reason(dict(tokens=ids,stop_reason='stop'))==0
    marker=next(ids for ids in ([200001,i] for i in range(200000,200020)) if tk.decode(ids)=='<|message_model|><|content_text|>')
    assert loop_reason(dict(tokens=prefix+marker+[5]*1000,stop_reason='length'))==0
    originals={}
    hashes={}
    for mod in policies:
        for arm in arms:
            h=[]
            for k in range(1,11):
                ar='shared' if k==1 else arm
                f=O/mod/ar
                req,parser,_,_=request(mod,ar,h)
                assert req==load(name(f,k,'request'))
                retried=request(mod,ar,h,True)[0]
                assert retried=={**req,'params':{**req['params'],'seed':m.SEED+DELTA+k-1}}
                raw=load(name(f,k,'sample'))
                obs=assess(raw,req,parser,h,ar)
                before={key:v for key,v in obs.items() if key!='period'}
                assert before==read(f/f'{k:02}-summary.json')
                originals[mod,ar,k]=(h.copy(),obs)
                hashes[mod+'/'+ar+'/'+str(k)]=m.digest(name(f,k,'sample'))
                h.append(obs['selected'])
            assert m.stats(h)==read(O/'results.json')[mod][arm]
    assert len(originals)==38 and sum(x[1]['stop']=='length' for x in originals.values())==8
    loops=[key for key,x in originals.items() if x[1]['period']]
    assert len(loops)==7
    print('Verified 38 frozen first draws, 7 eligible, 1 non-cycle cap. Guard and history checks passed.',flush=True)
    pin(ROOT/'plan.json',dict(source=cfg,script=m.digest(__file__),guard=m.digest(GUARDS/'guard.py'),
        trigger='length, no answer, terminal exact period 1-64 repeated at least 8 times over >=256 tokens',
        max_retries=1,seed_delta=DELTA,original_loops=[list(key) for key in loops],sha256=hashes,shared_first=True,
        schedule='Use frozen response only for exact request. One fresh seed per eligible turn. Update future histories. Extra fixed-state probes separate.'))
    return originals

async def sample(client,req,prompt,params,tag):
    loc=C/digest(req)
    pin(loc/'request.json.gz',req)
    result=loc/'sample.json.gz'
    if not result.exists():
        if client is None:raise ValueError('Missing raw result for '+tag)
        t=time.time()
        print(time.strftime('%H:%M:%S'),tag,'requested',params.seed,flush=True)
        answer=await m.wait(client.sample(prompt=prompt,sampling_params=params,num_samples=1))
        raw=json.loads(json.dumps(dataclasses.asdict(answer),default=lambda a:a.tolist() if hasattr(a,'tolist') else a.model_dump(mode='json')))
        for a,b in zip(raw['sequences'],answer.sequences,strict=True):
            a['tokens']=b.tokens
            a['logprobs']=b.logprobs
        m.save(result,raw)
        m.save(loc/'timing.json',dict(seconds=time.time()-t,started=t))
    return load(result)

async def turn(client,mod,arm,h,folder):
    k=len(h)+1
    f=folder/mod/arm
    original=O/mod/arm
    tag=f'{folder.name} {mod} {arm} {k}'
    req,parser,prompt,params=request(mod,arm,h)
    frozen=req==load(name(original,k,'request'))
    pin(name(f,k,'request'),req)
    if frozen:raw=load(name(original,k,'sample'))
    else:raw=await sample(client,req,prompt,params,tag+' first')
    first=assess(raw,req,parser,h,arm)
    final=first
    attempts=[dict(origin='frozen' if frozen else 'new',key=digest(req),seed=params.seed,stop=first['stop'],period=first['period'],tokens=first['tokens'])]
    if first['period']:
        assert not first['selected'] and not first['final']
        rq,parser2,prompt2,params2=request(mod,arm,h,True)
        assert rq=={**req,'params':{**req['params'],'seed':params.seed+DELTA}}
        pin(name(f,k,'retry-request'),rq)
        redraw=await sample(client,rq,prompt2,params2,tag+' retry')
        final=assess(redraw,rq,parser2,h,arm)
        attempts.append(dict(origin='retry',key=digest(rq),seed=params2.seed,stop=final['stop'],period=final['period'],tokens=final['tokens']))
        raw=redraw
    pin(name(f,k,'sample'),raw)
    res=dict(**final,attempts=attempts,all_tokens=sum(a['tokens'] for a in attempts),before=m.stats(h))
    pin(f/f'{k:02}-summary.json',res)
    print(time.strftime('%H:%M:%S'),tag,'attempts',len(attempts),'final',final['stop'],'tokens',res['all_tokens'],'selected',len(final['selected']),'cumulative hits',final['summary']['hits'],flush=True)
    return final['selected']

async def branch(client,mod,arm):
    first=read(G/mod/'shared'/'01-summary.json')['selected']
    h=[first]
    while len(h)<10:
        h.append(await turn(client,mod,arm,h,G))
    pin(G/mod/f'{arm}.json',m.stats(h))

async def run_all(clients,originals):
    for mod in policies:await turn(clients[mod],mod,'shared',[],G)
    async def one(mod,arm):
        await branch(clients[mod],mod,arm)
        # Estimate rescue on the original failures even when those states disappear.
        for (policy,ar,k),(history,obs) in originals.items():
            if mod==policy and ar==arm and obs['period']:
                await turn(clients[mod],mod,arm,history,A)
    await asyncio.gather(*(one(p,a) for p in policies for a in arms))
    out={p:{a:read(G/p/f'{a}.json') for a in arms} for p in policies}
    pin(G/'results.json',out)
    print('Finished',json.dumps(out),flush=True)

async def main(mode,originals):
    if mode=='--check':return
    if mode=='--replay':return await run_all(dict.fromkeys(policies),originals)
    rest=tinker.RestClient()
    caps=await m.wait(rest.get_server_capabilities())
    assert any(x.model_name==FREE and x.sampleable and x.max_context_length==65536 for x in caps.supported_models)
    info=await m.wait(rest.get_weights_info_by_tinker_path(m.STATE))
    assert info.is_lora and info.lora_rank==8 and info.base_model==FREE
    service=tinker.ServiceClient(display_name='AssayLoop 1985 one terminal-cycle retry')
    ok=False
    try:
        print('Loading fixed update 300 for sampling only',flush=True)
        restored=await m.wait(service.create_training_client_from_state(m.STATE))
        meta=restored.get_info().model_dump(mode='json')
        assert meta['model_data']['model_name']==FREE and meta['lora_rank']==8 and not m.STATE.startswith('tinker://'+restored.model_id+'/')
        m.save(ROOT/f'load-{time.time_ns()}.json',meta)
        trained=await m.wait(restored.save_weights_and_get_sampling_client())
        base=await m.wait(service.create_sampling_client(base_model=FREE))
        await run_all(dict(base=base,rl300=trained),originals)
        ok=True
    finally:
        await asyncio.wait_for(service.close('success' if ok else 'errored'),timeout=50)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    if len(sys.argv)!=2 or sys.argv[1] not in ('--check','--run','--replay'):raise SystemExit('Use --check, --run or --replay')
    lock=(ROOT/'run.lock').open('a')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    asyncio.run(main(sys.argv[1],check()))
