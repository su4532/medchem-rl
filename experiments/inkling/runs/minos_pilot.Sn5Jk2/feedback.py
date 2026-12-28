"""Paired, timed, local evaluation using MINOS's released tools and reward."""
from check_oracle import *
import asyncio,dataclasses,fcntl,gzip,math,time,tomllib,traceback,copy
from importlib.metadata import version
import tinker
from tml_renderers import chat,renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input
from tml_renderers.parse_errors import ParseError
assert __debug__
OUT=ROOT/'format_feedback'
NOTICE='Your last response could not be parsed. No tool ran. Use the declared tool format to continue, or give a final answer if finished.'
modelplan=ROOT.parent/'assaybench_retry_caps.5S477P'/'plan.json'
parent=json.loads(modelplan.read_text())
BASE=parent['model']
STATE=parent['state']
assert BASE=='thinkingmachines/Inkling-2-Mini:peft:65536:free'
R=renderers.Inkling2(effort=.05)
T=tomllib.loads((TASK/'task.toml').read_text())['agent']['timeout_sec']
assert T==1200
names={s['function']['name'] for s in schema}
assert names=={'search_building_blocks','get_status','synthesize'}
ref=(ROOT/'O60885.fasta').read_text().splitlines()
aa=''.join(ref[1:])[43:477]
assert len(aa)==434 and aa[0]=='N' and aa[-1]=='T' and 'O60885' in ref[0]
context='BRD4_N44-T477. Human BRD4 reference sequence for residues 44–477. The deposited task specifies the residue range but does not independently confirm the sequence of the assay construct.\n'+aa
start=[dict(role='system',content=context),dict(role='user',content=prompt)]
def read(path):
 return json.loads(gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes())
def encode(obj):return json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def write(path,obj,pin=True):
 data=encode(obj)
 if pin and path.exists():
  assert read(path)==json.loads(data),str(path)
  return
 path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix('.partial')
 tmp.write_bytes(gzip.compress(data,compresslevel=2) if path.suffix=='.gz' else data)
 tmp.replace(path)
def make_input(history):
 chat_items=start+history
 a=chat.MessageList.from_openai_chat_dicts(chat_items,tools=copy.deepcopy(schema))
 spans,parser=R.render_for_completion(a)
 p=token_spans_to_tinker_model_input(spans)
 ids=p.to_ints()
 wire=R.tokenizer.decode(ids)
 assert prompt in wire and context in wire and 'AGENTS.md' not in wire
 assert all(x in wire for x in names) and 'Thinking effort level: 0.05' in wire
 assert all(x['content'] in wire for x in history if x['role']=='tool')
 return p,parser,len(ids)
def dispatch(ep,name,args):
 if name not in names or not isinstance(args,dict):return {'error':'Expected one declared tool with an argument object.'}
 if name=='synthesize':
  if any(not isinstance(args.get(k),list) for k in ('molecules','predicted_order')):return {'error':'Two arrays are required.'}
  if not all(isinstance(a,dict) and all(type(a.get(k))==int for k in ('bb1_id','bb2_id','bb3_id')) for a in args['molecules']):return {'error':'Expected three integer IDs per molecule.'}
  if any(type(i)!=int for i in args['predicted_order']):return {'error':'Use integer indices.'}
 if name=='search_building_blocks' and (args.get('position') not in ('bb1','bb2','bb3') or not isinstance(args.get('smarts'),str)):return {'error':'Invalid position or missing pattern.'}
 result=ep.call(name,args)
 assert result.get('top_metric_value_in_library') is None and 'ceiling' not in result
 assert ep.state.molecules_tested<=100 and ep.state.searches_performed<=200
 return result
def check():
 ep=Episode()
 parts=prompt.split('### Seed molecule #')
 assert len(parts)==6 and ep.state.molecules_tested==ep.state.searches_performed==0
 for s,body in zip(ep.seedrows,parts[1:],strict=True):
  assert s['hit']==1 and f"score: {s['score']:.2f}" in body and s['molecule_smiles'] in body
  for i in [1,2,3]:
   assert f"bb{i}_id: {s[f'bb{i}_id']} (SMILES: {s[f'bb{i}_smiles']})" in body
 f=ep.facts()
 assert reward.reward(f)==0 and reward.reward(dataclasses.replace(f,best_hit=f.ceiling))==1
 assert reward.reward(dataclasses.replace(f,best_hit=f.ceiling,molecules_tested=101))==0
 assert dispatch(ep,'get_status',{}).get('top_metric_value_in_library') is None
 assert 'error' in dispatch(ep,'not_a_tool',{})
 assert 'error' in dispatch(ep,'synthesize',dict(molecules=[{}],predicted_order=[1]))
 assert 'error' in dispatch(ep,'synthesize',dict(molecules=[{k:s[k] for k in ('bb1_id','bb2_id','bb3_id')}]*6,predicted_order=list(range(1,7))))
 assert ep.state.molecules_tested==0
 a=dispatch(ep,'search_building_blocks',dict(position='bb1',smarts='[#6]'))
 assert a['matches'] and ep.state.searches_performed==1
 z=dispatch(ep,'synthesize',dict(molecules=[{k:s[k] for k in ('bb1_id','bb2_id','bb3_id')}],predicted_order=[1]))
 assert z['results'][0]['molecule_id']==s['molecule_id'] and ep.state.molecules_tested==1 and ep.state.best_metric_value==f.base
 ep.state.molecules_tested=100
 assert 'error' in dispatch(ep,'synthesize',dict(molecules=[{k:s[k] for k in ('bb1_id','bb2_id','bb3_id')}],predicted_order=[1]))
 ep.state.searches_performed=200
 assert 'error' in dispatch(ep,'search_building_blocks',dict(position='bb1',smarts='[#6]'))
 print('Verified inputs, five starting hits, tools, hidden ceiling, budgets and reward.',make_input([])[2],flush=True)
 write(OUT/'plan.json',dict(parent_plan=sha(ROOT/'plan.json'),diagnostic='After an unparseable response, issue a generic format error and continue under the original clock and budget',benchmark='MINOS STRELKA 1.0.0 paired local pilot',instance=TASK.name,model=BASE,checkpoint=STATE,
  tools=schema,release_sha256=checked,manifest=sha(src/'minos-manifest.json'),source=sha(Path(__file__)),oracle_bridge=sha(ROOT/'check_oracle.py'),
  python=sys.version,tinker=version('tinker'),renderer=version('tml-renderers'),duckdb=duckdb.__version__,rdkit=rdkit.__version__,
  sequence_reference=dict(source='https://rest.uniprot.org/uniprotkb/O60885.fasta',region=[44,477],reference_sha256=sha(ROOT/'O60885.fasta'),
  fragment_sha256=hashlib.sha256(aa.encode()).hexdigest(),verified_construct=False),
  seeds='86430900 + turn; add 1000000 once for pre-answer token cap',budget=100,max_searches=200,agent_seconds=T,effort=.05,temperature=1.,top_p=1.,top_k=-1,
  history='verbatim user instruction, stable reference, assistant answers, serialized tools and tool returns; omit private thinking. Evict oldest complete tool exchanges only if over context.',
  timeout='wall clock per arm from first request, timed-out model call is logged and never executed'))
def progress(ep,label,turn,phase,**kw):
 f=ep.facts()
 row=dict(model=label,turn=turn,phase=phase,tested=f.molecules_tested,searches=f.searches_performed,starting=f.base,best=f.best_hit,score=reward.reward(f),**kw)
 write(OUT/label/'progress.json',row,pin=False)
 print(time.strftime('%H:%M:%S'),label,turn,phase,'tests',f.molecules_tested,'searches',f.searches_performed,'score',round(reward.reward(f),4),flush=True)
def decoded(raw,parser,k):
 tokens=raw['tokens']
 output=chat.MessageList.from_messages(parser.parse_tokens(tokens).messages).to_openai_chat_dicts()
 assistant=[x for x in output if x['role']=='assistant']
 calls=[c['function'] for x in assistant for c in (x.get('tool_calls') or [])]
 content='\n'.join(x['content'] for x in assistant if isinstance(x.get('content'),str) and x['content'])
 return dict(role='assistant',content=content or None,tool_calls=[dict(type='function',id=f't{k}_{n}',function=fn) for n,fn in enumerate(calls)])
async def episode(label,client):
 ep=Episode()
 dest=OUT/label
 path=dest/'start.json'
 if not path.exists():
  assert client is not None
  write(path,dict(time=time.time()))
 t0=read(path)['time']
 blocks=[]
 k=0
 reason=None
 while reason is None:
  k+=1
  folder=dest/f'{k:04d}'
  flag=folder/'end.json'
  if flag.exists():
   reason=read(flag)['reason']
   break
  first=0
  while True:
   history=[u for block in blocks[first:] for u in block]
   model_input,parser,n=make_input(history)
   if n<=57344:break
   if first+1>=len(blocks):break
   first+=1
  if n>=65536:
   reason='context exhausted'
   break
  for j in (0,1):
   spec=tinker.SamplingParams(max_tokens=min(32768,65536-n),temperature=1.,top_p=1.,top_k=-1,seed=86430900+k+j*1000000,stop=R.stop())
   d=folder/str(j)
   req=dict(policy=BASE if label=='base' else STATE,prompt=model_input.model_dump(mode='json'),visible=start+history,tools=schema,params=spec.model_dump(mode='json'),dropped=first)
   if j==0:orig=req
   else:assert req==dict(orig,params=dict(orig['params'],seed=orig['params']['seed']+1000000))
   write(d/'request.json.gz',req)
   target=d/'response.json.gz'
   if not target.exists():
    assert client is not None
    if (ROOT/'STOP').exists():raise RuntimeError('STOP')
    if time.time()>=t0+T:
     reason='agent timeout'
     write(flag,dict(reason=reason))
     break
    progress(ep,label,k,'sampling',attempt=j,time_left=int(t0+T-time.time()))
    ans=await asyncio.wait_for(client.sample(prompt=model_input,sampling_params=spec,num_samples=1),timeout=3600)
    assert len(ans.sequences)==1
    z=ans.sequences[0]
    write(target,dict(tokens=z.tokens,logprobs=z.logprobs,stop_reason=z.stop_reason,returned=time.time()))
   raw=read(target)
   if raw['returned']>t0+T:
    reason='agent timeout'
    break
   assert raw['stop_reason'] in ('stop','length')
   if raw['stop_reason']=='length' and j==0 and 200004 not in raw['tokens']:continue
   break
  if reason:break
  if raw['stop_reason']=='length':
   reason='output limit'
   break
  try:msg=decoded(raw,parser,k)
  except ParseError:
   block=[dict(role='user',content=NOTICE)]
   write(folder/'exchange.json',dict(messages=block,tests=ep.state.molecules_tested,searches=ep.state.searches_performed,format_error=True))
   blocks.append(block)
   if client is not None:progress(ep,label,k,'format error')
   continue
  calls=msg['tool_calls']
  block=[msg]
  for c in calls:
   name=c['function']['name']
   try:args=json.loads(c['function']['arguments'])
   except (ValueError,TypeError):args=None
   answer=dispatch(ep,name,args)
   block.append(dict(role='tool',name=name,tool_call_id=c['id'],content=json.dumps(answer,ensure_ascii=False,allow_nan=False,separators=(',',':'))))
  write(folder/'exchange.json',dict(messages=block,tests=ep.state.molecules_tested,searches=ep.state.searches_performed))
  blocks.append(block)
  if client is not None:progress(ep,label,k,'answered',tools=[c['function']['name'] for c in calls])
  if not calls:reason='final response' if msg.get('content') else 'empty response'
  elif ep.state.molecules_tested==100 and any(c['function']['name']=='get_status' for c in calls):reason='budget and status'
 f=ep.facts()
 write(dest/'oracle_facts.json',dataclasses.asdict(f))
 write(dest/'result.json',dict(tests=f.molecules_tested,searches=f.searches_performed,reason=reason,starting=f.base,best=f.best_hit,score=reward.reward(f),turn=k))
 progress(ep,label,k,reason)
async def main(action):
 check()
 if action=='--check':return
 if action=='--replay':
  await episode('ppo300',None)
  return
 assert action=='--run'
 rest=tinker.RestClient()
 info=await rest.get_weights_info_by_tinker_path(STATE)
 assert info.is_lora and info.lora_rank==8 and info.base_model==BASE
 caps=await rest.get_server_capabilities()
 assert any(x.model_name==BASE and x.sampleable and x.max_context_length==65536 for x in caps.supported_models)
 service=tinker.ServiceClient(display_name='MINOS BRD4 format feedback diagnostic')
 ok=False
 try:
  adapter=await service.create_training_client_from_state(STATE)
  meta=adapter.get_info().model_dump(mode='json')
  assert meta['model_data']['model_name']==BASE and meta['lora_rank']==8
  write(OUT/f'load-{time.time_ns()}.json',meta)
  trained=await adapter.save_weights_and_get_sampling_client()
  await episode('ppo300',trained)
  ok=True
 finally:await asyncio.wait_for(service.close('success' if ok else 'errored'),timeout=50)
if __name__=='__main__':
 lock=open(OUT/'lock','a')
 fcntl.flock(lock.fileno(),fcntl.LOCK_NB|fcntl.LOCK_EX)
 asyncio.run(main(sys.argv[1]))
