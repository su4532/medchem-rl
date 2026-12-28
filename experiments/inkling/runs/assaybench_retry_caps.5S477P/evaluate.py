"""One retry for any capped draw that did not return an answer. No training."""
import asyncio, csv, dataclasses, fcntl, hashlib, json, os, sys, time
from importlib.metadata import version
from pathlib import Path
HERE=Path(__file__).resolve().parent
RETRY=HERE.parent/'assaybench_retry.LQvvfe'
sys.path.insert(0,str(RETRY))
import retry as legacy
m=legacy.m
tinker=m.tinker
os.chdir(HERE)
assert __debug__
read,load,pin,sha=m.read,m.load,m.pin,m.digest
SRC=legacy.SRC
OLD=read(RETRY/'plan.json')
DATA=HERE/'inputs'
OUT=HERE/'results'
SOURCE=HERE.parent/'assaybench_more.xPqaeS'
ORIGINAL=read(SOURCE/'plan.json')
# Restrict fresh calls in this continuation to the two affected paths, including changed descendants.
AFFECTED={('2462','unrestricted','rl300','hidden'):10,('2462','unrestricted','rl300','real'):8}
def qualifies(seq):
 # Stop/length are the only valid finish reasons. An incomplete answer is never scored.
 return seq['stop_reason']=='length' and 200004 not in seq['tokens']
def test_trigger():
 assert m.renderer.tokenizer.decode([200004])=='<|content_text|>'
 assert qualifies(dict(stop_reason='length',tokens=[200001,200008,77,78]))
 assert not qualifies(dict(stop_reason='stop',tokens=[200001,200008,77,78]))
 assert not qualifies(dict(stop_reason='length',tokens=[200001,200004,77,78]))
def check_source():
 assert sha(SOURCE/'evaluate.py')==ORIGINAL['sources']['evaluate.py']
 assert sha(SOURCE/'screens.json')==sha(HERE/'screens.json')
 assert ORIGINAL['state']==m.STATE and ORIGINAL['model']==FREE and ORIGINAL['seed_delta']==legacy.DELTA
 assert all(sha(f)==ORIGINAL['sources'][str(SOURCE/'inputs'/f.parent.name/f.name)] for f in DATA.glob('*/*.json'))
 assert (SOURCE/'DONE').is_file()
 first=list((SOURCE/'results').glob('*/*/*/*/*/0/sample.json.gz'))
 assert len(first)==152
 omitted=set()
 for file in first:
  d=file.parents[1]
  r=read(d/'decision.json')
  if qualifies(load(file)['sequences'][0]) and len(r['attempts'])==1:
   omitted.add((r['screen'],r['mode'],r['model'],r['arm'],r['turn']))
 assert omitted=={(*k,t) for k,t in AFFECTED.items()}
 test_trigger()

FREE=legacy.FREE
MODELS=('base','rl300')
ARMS=('real','hidden')
SCREENS=tuple(read('screens.json'))
FILTERS={'reference':(.95,20),'unrestricted':(1.,-1)}
H=10
SIZE=100
CAP=32768
SEEDS={'U_1736_dec':85748300,'2462':85748400}
assert SCREENS==tuple(SEEDS)
def event(action,**kwargs):
 row=dict(time=time.time(),action=action,**kwargs)
 with open('events.jsonl','a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
 print(time.strftime('%H:%M:%S'),action,*kwargs.values(),flush=True)

class Screen:
 def __init__(self,sid):
  self.sid=sid
  self.ctx=read(DATA/sid/'context.json')
  lab=read(DATA/sid/'labels.json')
  assert self.ctx['dataset_name']==lab['dataset_name']==sid and self.ctx['yearfold0']=='test'
  self.ctx['phenotype']=self.ctx['phenotype'].removesuffix('.')
  self.ctx.update(question=m.template.format().format(**self.ctx),organism='Homo sapiens',gene_symbol_convention='HGNC')
  self.labels=dict(zip(lab['genes'],lab['hits'],strict=True))
  self.n=len(self.labels)
  self.nhits=sum(self.labels.values())
  cfg=read('screens.json')[sid]
  assert (self.n,self.nhits)==(cfg['num_genes'],cfg['num_hits']) and self.n==len(lab['genes'])
 def steps(self,hist,flip=False):
  return [m.StepRecord(step=i,acquired_batch=b,new_observations=[
   m.Observation(candidate=g,label={'hit':bool(self.labels.get(g,False)) ^ flip}) for g in b]) for i,b in enumerate(hist,1)]
 def messages(self,arm,hist,flip=False):
  system,user,n=m.policy(arm)._build_prompt(self.steps(hist,flip),SIZE,self.ctx)
  assert n==SIZE
  return [dict(role='system',content=system),dict(role='user',content=user)]
 def request(self,mod,mode,arm,hist,retry=0):
  messages=self.messages(arm,hist)
  native=m.chat.MessageList.from_openai_chat_dicts(messages)
  assert native.to_openai_chat_dicts()==messages
  spans,parser=m.renderer.render_for_completion(native)
  prompt=m.token_spans_to_tinker_model_input(spans)
  ids=prompt.to_ints()
  txt=m.renderer.tokenizer.decode(ids)
  assert all(x['content'] in txt for x in messages)
  assert txt.count('Thinking effort level: 0.05')==1 and len(ids)+CAP<=65536 and 'AGENTS.md' not in txt
  p,k=FILTERS[mode]
  params=tinker.SamplingParams(seed=SEEDS[self.sid]+len(hist)+legacy.DELTA*retry,
   max_tokens=CAP,temperature=1.,top_p=p,top_k=k,stop=m.renderer.stop())
  req=dict(model=m.STATE if mod=='rl300' else FREE,messages=messages,prompt=prompt.model_dump(mode='json'),params=params.model_dump(mode='json'))
  return req,parser,prompt,params
 def select(self,text,hist,arm,msg):
  excluded=set(sum(hist,[]))
  available=[g for g in m.GENES if g not in excluded]
  with m.patch.object(m.upstream,'complete_ex',return_value=m.SimpleNamespace(text=text,reasoning='')) as stub:
   names=m.policy(arm).suggest(self.steps(hist),available,SIZE,task_context=self.ctx)
   assert stub.call_count==1 and stub.call_args.kwargs['prompt']==msg[1]['content'] and stub.call_args.kwargs['system']==msg[0]['content']
  assert len(names)==len(set(names))<=SIZE and set(names)<=m.U and not set(names)&excluded
  return names
 def score(self,h):
  g=sum(h,[])
  assert len(g)==len(set(g)) and set(g)<=m.U
  n=sum(x in self.labels for x in g)
  hits=sum(self.labels.get(x,0) for x in g)
  excused=len(g)-n
  budget=SIZE*len(h)
  denom=budget-excused
  return dict(rounds=len(h),unique=len(g),measured=n,hits=hits,screen_hits=self.nhits,
    missing_slots=budget-len(g),out_of_library=excused,recovery_pct=100*hits/self.nhits,
    enrichment=hits*self.n/(self.nhits*denom) if denom else 0.)

def preflight():
 check_source()
 assert m.FREE==FREE==OLD['source']['base'] and m.STATE==OLD['source']['trained']
 assert sha(RETRY/'retry.py')==OLD['script'] and sha(legacy.GUARDS/'guard.py')==OLD['guard']
 prev=OLD['source']
 assert (version('tinker'),version('tml-renderers'))==(prev['tinker'],prev['renderer'])
 assert sha(SRC/'matched.py')==prev['script'] and sha(SRC/m.wheel)==prev['package']
 assert all(sha(SRC/k)==v for k,v in prev['reference'].items())
 for s in SCREENS:
  env=Screen(s)
  pos=next(x for x in env.labels if env.labels[x] and x in m.U)
  neg=next(x for x in env.labels if not env.labels[x] and x in m.U)
  h=[[pos,neg]]
  assert env.messages('real',[])==env.messages('hidden',[])==env.messages('shared',[])
  assert env.messages('hidden',h)==env.messages('hidden',h,True)
  assert env.messages('real',h)!=env.messages('real',h,True)
  assert env.score(h)['hits']==1 and env.score([[]])['hits']==0
  assert env.score([[neg]])['hits']==0
  for arm in ARMS:
   msgs=env.messages(arm,h)
   options=[x for x in m.GENES if x not in (pos,neg)][:130]
   assert env.select(','.join([neg,pos,'ZZ_NOT_IN_POOL']+options[:1]+options),h,arm,msgs)==options[:100]
   assert env.select('',h,arm,msgs)==[]
   env.request('base','reference',arm,[m.GENES[i:i+100] for i in range(0,900,100)])
   for mod in MODELS:
    old=env.request(mod,'reference',arm,h)[0]
    alt=env.request(mod,'unrestricted',arm,h)[0]
    assert alt==dict(old,params=dict(old['params'],top_p=1.,top_k=-1))
    red=env.request(mod,'unrestricted',arm,h,1)[0]
    assert red==dict(alt,params=dict(alt['params'],seed=alt['params']['seed']+1000000))
  pin(HERE/'checks'/s/'first.json',env.messages('real',[]))
  print('Offline prompt, eligibility, feedback mask, scoring and retry checks passed',s,flush=True)
 files=[Path('screens.json'),Path('fetch.py'),Path('evaluate.py'),*DATA.glob('*/*.json')]
 pin(HERE/'plan.json',dict(version=2,parent_plan=sha(SOURCE/'plan.json'),parent_results=sha(SOURCE/'results.json'),
   reuse='exact same path and serialized request only',new_calls_max=6,sources={str(f):sha(f) for f in files},original_plan=sha(RETRY/'plan.json'),
   sdk=version('tinker'),renderer=version('tml-renderers'),model=FREE,state=m.STATE,order=list(SCREENS),
   modes={k:dict(top_p=p,top_k=n) for k,(p,n) in FILTERS.items()},temperature=1.,effort=.05,limit=CAP,
   seeds=SEEDS,seed_delta=legacy.DELTA,retries=1,trigger='first draw ended at token cap before any answer channel, regardless of repetition',rounds=H,batch=SIZE,
   request_count=152,max_calls=304,shared_first=True,selection='next two screens in the pinned manifest after 1985',
   primary='paired feedback minus hidden enrichment per policy and screen, with hit recovery and usable decisions',
   benchmark_source=sha(SRC/'assayloop-test.yaml')))

def decode(raw,parser):
 assert len(raw['sequences'])==1
 seq=raw['sequences'][0]
 ids=seq['tokens']
 assert seq['stop_reason'] in ('stop','length') and 0<len(ids)<=CAP
 if seq['stop_reason']=='length':
  assert len(ids)==CAP
  return '',legacy.loop_reason(seq)
 obj=m.chat.MessageList.from_messages(parser.parse_tokens(ids).messages).to_openai_chat_dicts()
 return '\n'.join(x['content'] for x in obj if x.get('role')=='assistant' and isinstance(x.get('content'),str) and x['content'].strip()),0

async def one_turn(client,env,mod,mode,arm,hist):
 k=len(hist)+1
 path=OUT/env.sid/mode/mod/arm/f'{k:02}'
 tag=str(path.relative_to(OUT))
 attempts=[]
 for j in (0,1):
  req,parser,prompt,params=env.request(mod,mode,arm,hist,j)
  if j==0:first=req
  else:
   assert attempts[0]['stop']=='length' and eligible and req==dict(first,params=dict(first['params'],seed=first['params']['seed']+legacy.DELTA))
  directory=path/str(j)
  pin(directory/'request.json.gz',req)
  target=directory/'sample.json.gz'
  old=SOURCE/'results'/tag/str(j)
  if not target.exists() and client is not None and (old/'sample.json.gz').exists() and req==load(old/'request.json.gz'):
   # A frozen response can be reused only when even the rendered prompt and seed match.
   assert legacy.digest(req)==read(old.parent/'decision.json')['attempts'][j]['request']
   m.save(target,load(old/'sample.json.gz'))
  if not target.exists():
   if client is None:raise FileNotFoundError(target)
   first_changed=AFFECTED[(env.sid,mode,mod,arm)]
   assert k>first_changed or (k==first_changed and j==1)
   assert mod=='rl300' and mode=='unrestricted' and client is not False
   if (HERE/'STOP').exists():raise RuntimeError('STOP requested')
   t=time.monotonic()
   event('sample',turn=tag,attempt=j,seed=params.seed)
   ans=await m.wait(client.sample(prompt=prompt,sampling_params=params,num_samples=1))
   raw=json.loads(json.dumps(dataclasses.asdict(ans),default=lambda a:a.tolist() if hasattr(a,'tolist') else a.model_dump(mode='json')))
   for a,b in zip(raw['sequences'],ans.sequences,strict=True):
    a['tokens']=b.tokens
    a['logprobs']=b.logprobs
   m.save(target,raw)
   event('return',turn=tag,attempt=j,tokens=len(ans.sequences[0].tokens),seconds=round(time.monotonic()-t,2))
  raw=load(target)
  final,period=decode(raw,parser)
  seq=raw['sequences'][0]
  attempts.append(dict(seed=params.seed,stop=seq['stop_reason'],period=period,tokens=len(seq['tokens']),request=legacy.digest(req)))
  eligible=qualifies(seq)
  if not eligible:break
 selected=env.select(final,hist,arm,req['messages'])
 score=env.score(hist+[selected])
 before=env.score(hist)
 out=dict(screen=env.sid,model=mod,mode=mode,arm=arm,turn=k,attempts=attempts,final=final,selected=selected,
    measured=score['measured']-before['measured'],new_hits=score['hits']-before['hits'],summary=score)
 recorded=(path/'decision.json').exists()
 pin(path/'decision.json',out)
 if not recorded and (env.sid,mode,mod,arm) in AFFECTED and k>=AFFECTED[(env.sid,mode,mod,arm)]:
  event('decision',turn=tag,draws=len(attempts),measured=out['measured'],hits=score['hits'])
 return selected

async def trajectory(client,sid,mod,mode):
 env=Screen(sid)
 initial=await one_turn(client,env,mod,mode,'shared',[])
 async def branch(arm):
  h=[initial]
  for k in range(2,H+1):h.append(await one_turn(client,env,mod,mode,arm,h))
  score=env.score(h)
  pin(OUT/sid/mode/mod/(arm+'.json'),score)
  return score
 result=await asyncio.gather(*(branch(arm) for arm in ARMS))
 return dict(zip(ARMS,result))

async def run(clients):
 keys=[(sid,mod,mode) for sid in SCREENS for mode in FILTERS for mod in MODELS]
 results=await asyncio.gather(*(trajectory(clients[mod],sid,mod,mode) for sid,mod,mode in keys))
 pin(HERE/'results.json',{'/'.join(k):v for k,v in zip(keys,results)})
 assert len(list(OUT.glob('*/*/*/*/*/decision.json')))==152
 print('All 16 trajectories complete.',flush=True)

async def main(mode):
 preflight()
 if mode=='--check':return
 if mode=='--replay':return await run(dict.fromkeys(MODELS))
 rest=tinker.RestClient()
 caps=await m.wait(rest.get_server_capabilities())
 assert any(x.model_name==FREE and x.sampleable and x.max_context_length==65536 for x in caps.supported_models)
 info=await m.wait(rest.get_weights_info_by_tinker_path(m.STATE))
 assert info.is_lora and info.lora_rank==8 and info.base_model==FREE
 service=tinker.ServiceClient(display_name='AssayLoop retry two missed pre-answer cutoffs')
 ok=False
 try:
  event('loading',state=m.STATE)
  restored=await m.wait(service.create_training_client_from_state(m.STATE))
  meta=restored.get_info().model_dump(mode='json')
  assert meta['model_data']['model_name']==FREE and meta['lora_rank']==8 and not m.STATE.startswith('tinker://'+restored.model_id+'/')
  m.save(HERE/f'load-{time.time_ns()}.json',meta)
  trained=await m.wait(restored.save_weights_and_get_sampling_client())
  base=False  # Base paths must replay entirely from saved evidence.
  await run(dict(base=base,rl300=trained))
  ok=True
 finally:
  await asyncio.wait_for(service.close('success' if ok else 'errored'),timeout=50)
 if ok:event('finished')
if __name__=='__main__':
 if len(sys.argv)!=2 or sys.argv[1] not in ('--run','--replay','--check'):raise SystemExit('Choose --run, --check or --replay.')
 if sys.argv[1]=='--run':
  lock=(HERE/'run.lock').open('a')
  fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
 asyncio.run(main(sys.argv[1]))
