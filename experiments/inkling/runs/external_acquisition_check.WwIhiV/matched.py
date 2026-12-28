"""Retrospective one-screen transfer pilot. Run with ../.venv-tinker/bin/python."""
import asyncio, json, statistics, csv, io, zipfile, gzip, fcntl, re, os, hashlib, time, sys
from importlib.metadata import version
from pathlib import Path
from tml_renderers import chat,renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input
import tinker
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
T=Path("genentech")
T.mkdir(exist_ok=True)
def read(p):return json.loads(Path(p).read_text())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,data):
 p=Path(p)
 p.parent.mkdir(exist_ok=True,parents=True)
 q=p.with_suffix('.temp')
 raw=json.dumps(data,allow_nan=False,sort_keys=True)
 if p.suffix=='.gz':q.write_bytes(gzip.compress(raw.encode(),compresslevel=2))
 else:q.write_text(raw+'\n')
 q.replace(p)
def load(p):return json.loads(gzip.decompress(p.read_bytes()))
def pin(p,data):
 if p.exists():
  assert (load(p) if p.suffix=='.gz' else read(p))==data, p
 else:save(p,data)
s=read("screen-1985.json")
assert s['yearfold0']=='test' and s['dataset_name']=='1985' and s['cell_line']=='NALM-6'
L=dict(zip(s['relevance_genes'],s['hit'],strict=True))
assert len(L)==18873 and sum(L.values())==216
def labels(g):return ('hit' if L[g] else 'miss') if g in L else 'unavailable'
wheel=next(Path('.').glob('assaybench-0.2.1*.whl'))
with zipfile.ZipFile(wheel) as z:
 U={x['Approved symbol'] for x in csv.DictReader(io.StringIO(z.read('assaybench/data/hgnc/all_genes.tsv').decode()),delimiter='\t')}
assert len(U)>18000
PROVIDER=read('../rl_update300_full_context_20261224/launch-plan.json')
FREE='thinkingmachines/Inkling-2-Mini:peft:65536:free'
assert PROVIDER["model"]==FREE
STATE=PROVIDER['state']
H=10
BATCH=100
MAX=32768
SEED=85748200
renderer=renderers.Inkling2(effort=0.05)
from types import SimpleNamespace,ModuleType
import yaml
from unittest.mock import patch
SRC=ROOT/'reference/src'
sys.path.insert(0,str(SRC))
# Use Tinker for model calls. No reference provider is set up or called.
adapter=ModuleType("assayloop.llm.client")
class Model:
 def resolved(self):return self
adapter.LLMClientConfig=Model
def offline_only(**kw):raise RuntimeError("no provider")
adapter.complete_ex=offline_only
sys.modules[adapter.__name__]=adapter
from assayloop.acquisitions import llm_single_acq as upstream
from assaybench.core.types import Observation,StepRecord
from assayloop.llm.parse_genes import extract_gene_list
import logging
logging.getLogger('assayloop.acquisitions.llm_single').setLevel(logging.ERROR)
def policy(branch):
 return upstream.LLMSingleAcquisition(llm=Model(),reveal_labels=branch!='hidden',oversample_factor=1.)
GENES=read('reference/deployment/data/f2_genes.json')
U=set(GENES)
assert len(U)==21147
ctx=read('context-1985.json')
assert ctx['dataset_name']==s['dataset_name']
ctx['phenotype']=ctx['phenotype'].removesuffix('.')
template=yaml.safe_load((SRC/'assaybench/data/prompts/objective_prompts.yaml').read_text())['biogrid_ranking_prompt']
ctx.update(question=template.format().format(**ctx),organism='Homo sapiens',gene_symbol_convention='HGNC')
cfg=yaml.safe_load(Path('reference/configs/lm/collect-assayllm.yaml').read_text())['lm']
assert cfg['max_tokens']==MAX and cfg['temperature']==1 and cfg['top_p']==.95 and cfg['top_k']==20 and cfg['chat_template_kwargs']['enable_thinking']
def steps(history,flip=False):
 out=[]
 for k,choices in enumerate(history):
  obs=[Observation(candidate=g,label={'hit':bool(L.get(g,False)) ^ flip}) for g in choices]
  out.append(StepRecord(step=k+1,acquired_batch=choices,new_observations=obs))
 return out
def observations(history,arm,flip=False):
 system,user,count=policy(arm)._build_prompt(steps(history,flip),BATCH,ctx)
 assert count==BATCH
 return [dict(role='system',content=system),dict(role='user',content=user)]
def select(text,hist,arm,messages):
 # The original acquisition runs on a replay of the answer we just sampled.
 excluded=set(sum(hist,[]))
 available=[g for g in GENES if g not in excluded]
 p=policy(arm)
 with patch.object(upstream,'complete_ex',return_value=SimpleNamespace(text=text,reasoning='')) as stub:
  names=p.suggest(steps(hist),available,BATCH,task_context=ctx)
  assert stub.call_count==1 and stub.call_args.kwargs['prompt']==messages[1]['content']
  assert stub.call_args.kwargs['system']==messages[0]['content']
 assert len(names)==len(set(names))<=BATCH and set(names)<=U and not set(names)&excluded
 return names,len(extract_gene_list(text))

def prep(arm,hist):
 messages=observations(hist,arm)
 native=chat.MessageList.from_openai_chat_dicts(messages)
 assert native.to_openai_chat_dicts()==messages
 spans,parser=renderer.render_for_completion(native)
 prompt=token_spans_to_tinker_model_input(spans)
 ids=prompt.to_ints()
 txt=renderer.tokenizer.decode(ids)
 assert all(m['content'] in txt for m in messages)
 assert 'Thinking effort level: 0.05' in txt and len(ids)+MAX<=65536
 params=tinker.SamplingParams(max_tokens=MAX,temperature=1.,top_p=.95,top_k=20,stop=renderer.stop(),seed=SEED+len(hist))
 return messages, parser, prompt, params
def stats(h):
 g=[i for b in h for i in b]
 assert len(set(g))==len(g)
 n=sum(i in L for i in g)
 wins=sum(L.get(i,0) for i in g)
 exc=sum(i in U and i not in L for i in g)
 eff=BATCH*len(h)-exc
 return dict(rounds=len(h),unique=len(g),measured=n,hits=wins,missing_slots=len(h)*BATCH-len(g),out_of_library=exc,unknown=len(g)-n-exc,recovery_pct=wins*100/216,enrichment=wins*18873/(216*eff) if eff else 0)
def check():
 a=next(g for g in L if L[g] and g in U); b=next(g for g in L if not L[g] and g in U)
 assert stats([[a,b]])['hits']==1 and stats([[b]])['hits']==0
 assert observations([],'shared')==observations([],'hidden')==observations([],'real')
 assert observations([[a,b]],'hidden')==observations([[a,b]],'hidden',True)
 assert observations([[a,b]],'real')!=observations([[a,b]],'real',True)
 for ar in ('real','hidden'):
  hist=[[a,b]]
  q=prep(ar,hist)[0]
  names=[x for x in GENES if x not in (a,b)][:130]
  output,raw=select(','.join([a]*10+['BAD!!',b,names[0]]+names),hist,ar,q)
  assert output==names[:100]
  assert select('',hist,ar,q)[0]==[]
  prep(ar,[GENES[n:n+100] for n in range(0,900,100)])
 print('Reference prompt, mask, filtering and scoring checks passed',flush=True)
async def wait(f):return await asyncio.wait_for(f,timeout=3600)
async def decision(client,model,arm,hist):
 k=len(hist)+1
 out=T/model/arm
 messages,parser,prompt,params=prep(arm,hist)
 request=dict(model=STATE if model=='rl300' else FREE,messages=messages,prompt=prompt.model_dump(mode='json'),params=params.model_dump(mode='json'))
 pin(out/f'{k:02}-request.json.gz',request)
 result=out/f'{k:02}-sample.json.gz'
 if not result.exists():
  if not client:raise ValueError('Missing cached response')
  ans=await wait(client.sample(prompt=prompt,sampling_params=params,num_samples=1))
  import dataclasses
  raw=json.loads(json.dumps(dataclasses.asdict(ans),default=lambda a:a.tolist() if hasattr(a,'tolist') else a.model_dump(mode='json')))
  for q,a in zip(raw['sequences'],ans.sequences,strict=True):
   q['tokens']=a.tokens
   q['logprobs']=a.logprobs
  save(result,raw)
 seq=load(result)['sequences'][0]
 tokens=seq['tokens']
 final=''
 if seq['stop_reason']=='stop':
  parsed=parser.parse_tokens(tokens)
  msgs=chat.MessageList.from_messages(parsed.messages).to_openai_chat_dicts()
  texts=[m['content'] for m in msgs if m.get('role')=='assistant' and isinstance(m.get('content'),str) and m['content'].strip()]
  if texts:final='\n'.join(texts)
 selected,count=select(final,hist,arm,messages)
 res=dict(summary=stats(hist+[selected]),selected=selected,raw_count=count,stop=seq['stop_reason'],tokens=len(tokens),final=final)
 pin(out/f'{k:02}-summary.json',res)
 print(model,arm,k,'n',len(selected),'raw',count,'tok',len(tokens),'hits',res['summary']['hits'],seq['stop_reason'],flush=True)
 return selected
async def trajectory(client,model):
 x=await decision(client,model,'shared',[])
 async def proceed(arm):
  hist=[x]
  for _ in range(1,H):hist.append(await decision(client,model,arm,hist))
  return stats(hist)
 real,hidden=await asyncio.gather(proceed('real'),proceed('hidden'))
 r=dict(real=real,hidden=hidden,initial=stats([x]))
 pin(T/model/'totals.json',r)
 return r
async def main(offline):
 pin(T/'plan.json',dict(script=digest(__file__),repo=read("official-tree.json")['sha'],reference={str(p):digest(p) for p in Path("reference").rglob("*") if p.is_file() and p.suffix in {'.py','.yaml','.json'}},context=digest('context-1985.json'),effort=0.05,temperature=1.0,top_p=0.95,top_k=20,input=digest('screen-1985.json'),package=digest(wheel),tinker=version('tinker'),renderer=version('tml-renderers'),rounds=H,batch=BATCH,seed=SEED,limit=MAX,base=FREE,trained=STATE))
 if offline:
  return {name:await trajectory(None,name) for name in ('base','rl300')}
 rest=tinker.RestClient()
 caps=await wait(rest.get_server_capabilities())
 assert any(x.model_name==FREE and x.sampleable and x.max_context_length==65536 for x in caps.supported_models)
 info=await wait(rest.get_weights_info_by_tinker_path(STATE))
 assert info.is_lora and info.lora_rank==8 and info.base_model==FREE
 service=tinker.ServiceClient(display_name='AssayLoop 1985 released acquisition prompts')
 ok=False
 try:
  print('Loading update 300',flush=True)
  restored=await wait(service.create_training_client_from_state(STATE))
  meta=restored.get_info().model_dump(mode='json')
  assert meta['model_data']['model_name']==FREE and meta['lora_rank']==8 and not STATE.startswith('tinker://'+restored.model_id+'/')
  save(T/f'load-{time.time_ns()}.json',meta)
  print('Opening ephemeral sampler',flush=True)
  trained=await wait(restored.save_weights_and_get_sampling_client())
  base=await wait(service.create_sampling_client(base_model=FREE))
  a,b=await asyncio.gather(trajectory(base,'base'),trajectory(trained,'rl300'))
  ok=True
  return dict(base=a,rl300=b)
 finally:
  await asyncio.wait_for(service.close('success' if ok else 'errored'),timeout=50)
if __name__=='__main__':
 lock=(T/'run.lock').open('a')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
 check()
 if sys.argv[1:] in (['--replay'],['--run']):
  totals=asyncio.run(main(sys.argv[1]=='--replay'))
  pin(T/'results.json',totals)
  print(json.dumps(totals,indent=1))
