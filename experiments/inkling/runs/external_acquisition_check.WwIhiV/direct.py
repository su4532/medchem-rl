"""Retrospective one-screen transfer pilot. Run with ../.venv-tinker/bin/python."""
import asyncio, json, statistics, csv, io, zipfile, gzip, fcntl, re, os, hashlib, time, sys
from importlib.metadata import version
from pathlib import Path
from tml_renderers import chat,renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input
import tinker
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
T=Path("direct")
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
MAX=8192
SEED=85748200
renderer=renderers.Inkling2(effort=0.0)
SYSTEM="""You are playing an offline prediction benchmark using one archived human-cell screen. No real experiment will be performed.
Your goal is to recover as many distinct recorded hits as you can over 10 rounds of 100 selections. A hit is a gene whose knockout affected the response to cerivastatin in the NALM-6 human pre-B acute lymphoblastic leukemia cell line. A hit may affect the response in either direction.
Choose exactly 100 new, distinct, approved human gene symbols per round. Avoid aliases, duplicates, and previously selected symbols. Do not guess placeholder names. Select from the whole human genome. The recorded library is hidden. Each selection uses one slot. Repeated and unused slots earn no credit.
Return just a comma-separated list of 100 symbols on a single line. No numbering or explanation."""
_m=[dict(role='user',content='Format check')]
_base,_parser=renderer.render_for_completion(chat.MessageList.from_openai_chat_dicts(_m))
_example,=renderer.render_for_sft(chat.MessageList.from_openai_chat_dicts(_m+[dict(role='assistant',content='A')]))
MARKER=token_spans_to_tinker_model_input(_example.input_token_spans).to_ints()[len(token_spans_to_tinker_model_input(_base).to_ints()):][:2]
assert renderer.tokenizer.decode(MARKER)=='<|message_model|><|content_text|>'
def observations(history,arm):
 parts=[f"Round {len(history)+1} of {H}. Select {BATCH} additional genes."]
 if arm=='real':parts.append("Recorded results are available for prior selections.")
 if arm=='hidden':parts.append("Recorded results are withheld until the end. Prior selections are listed without outcomes.")
 for i,x in enumerate(history,1):
  parts.append('Round '+str(i)+' selections: '+','.join(x))
  if arm=='real':
   parts.append('Hits: '+(','.join(g for g in x if labels(g)=='hit') or 'none'))
   parts.append('Unavailable: '+(','.join(g for g in x if labels(g)=='unavailable') or 'none'))
   parts.append('All remaining selections in that round were misses.')
 return [dict(role='system',content=SYSTEM),dict(role='user',content='\n'.join(parts))]
def parse(text,past):
 text=text.strip().strip('\x60').strip()
 if text.startswith('[') and text.endswith(']'):text=text[1:-1]
 a=[q.strip(" \t'\"").upper() for q in re.split(r"[,;\n]",text) if q.strip()]
 names=[]
 for g in a[:BATCH]:
  if not re.fullmatch(r'[A-Z0-9][A-Z0-9.-]{0,35}',g) or g in past or g in names:continue
  names.append(g)
 return names,len(a)
def prep(arm,hist):
 messages=observations(hist,arm)
 native=chat.MessageList.from_openai_chat_dicts(messages)
 assert native.to_openai_chat_dicts()==messages
 spans,parser=renderer.render_for_completion(native)
 prompt=token_spans_to_tinker_model_input(spans)
 ids=prompt.to_ints()
 marker=MARKER
 ids=ids+marker
 assert renderer.tokenizer.decode(ids).endswith('<|message_model|><|content_text|>')
 prompt=tinker.ModelInput.from_ints(ids)
 txt=renderer.tokenizer.decode(ids)
 assert all(m['content'] in txt for m in messages)
 assert 'Thinking effort level: 0<' in txt and len(ids)+MAX<=65536
 params=tinker.SamplingParams(max_tokens=MAX,temperature=1.,top_p=1.,top_k=-1,stop=renderer.stop(),seed=SEED+len(hist))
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
 a=next(g for g in L if L[g]);b=next(g for g in L if not L[g])
 assert stats([[a,b]])['hits']==1
 assert stats([[b]])['hits']==0
 assert parse(a+','+a+','+b+','+'bad name',[b])[0]==[a]
 assert len(parse(','.join(list(L)[:102]),[])[0])==100
 assert 'Hits:' not in prep('hidden',[[a,b]])[0][-1]['content']
 assert 'Hits: '+a in prep('real',[[a,b]])[0][-1]['content']
 assert prep('shared',[])[0]==[dict(role='system',content=SYSTEM),dict(role='user',content='Round 1 of 10. Select 100 additional genes.')]
 assert stats([list(L)[:100]])['measured']==100
 for x in ('real','hidden'):
  prep(x,[list(L)[n:n+100]for n in range(0,900,100)])
 print('Offline prompt, scoring, budget and mask checks passed',flush=True)
async def wait(f):return await asyncio.wait_for(f,timeout=600)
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
  prefix=MARKER
  parsed=parser.parse_tokens(prefix+tokens)
  msgs=chat.MessageList.from_messages(parsed.messages).to_openai_chat_dicts()
  texts=[m['content'] for m in msgs if m.get('role')=='assistant' and isinstance(m.get('content'),str) and m['content'].strip()]
  if len(texts)==1:final=texts[0]
 selected,count=parse(final,{v for b in hist for v in b})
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
 pin(T/'plan.json',dict(script=digest(__file__),input=digest('screen-1985.json'),package=digest(wheel),tinker=version('tinker'),renderer=version('tml-renderers'),rounds=H,batch=BATCH,seed=SEED,effort=0.,prefill="assistant text marker only",limit=MAX,base=FREE,trained=STATE))
 if offline:
  return {name:await trajectory(None,name) for name in ('base','rl300')}
 rest=tinker.RestClient()
 caps=await wait(rest.get_server_capabilities())
 assert any(x.model_name==FREE and x.sampleable and x.max_context_length==65536 for x in caps.supported_models)
 info=await wait(rest.get_weights_info_by_tinker_path(STATE))
 assert info.is_lora and info.lora_rank==8 and info.base_model==FREE
 service=tinker.ServiceClient(display_name='AssayBench screen 1985 direct answer control')
 ok=False
 try:
  restored=await wait(service.create_training_client_from_state(STATE))
  meta=restored.get_info().model_dump(mode='json')
  assert meta['model_data']['model_name']==FREE and meta['lora_rank']==8 and not STATE.startswith('tinker://'+restored.model_id+'/')
  save(T/f'load-{time.time_ns()}.json',meta)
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
