"""Rebuild AssayBench prompts, masks and scores from the released package independently."""
import csv, json, gzip, sys, math, hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
P=R.parent/'external_acquisition_check.WwIhiV'
sys.path.append(str(P/'reference/src'))
from assayloop.acquisitions.llm_single_acq import LLMSingleAcquisition
from assaybench.core.types import Observation,StepRecord
from assaybench.utils.prompt_loaders import load_objective_prompt
from assaybench.data.screens import screen_from_example
from assayloop.llm.parse_genes import extract_gene_list
from assaybench.benchmark.sequential import enrichment_factor,fraction_of_hits,classify_acquisitions
def read(f):return json.loads(f.read_text())
def binary(f):return json.loads(gzip.decompress(f.read_bytes()))
def key(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def hascycle(s):
 a=s['tokens']
 if s['stop_reason']!='length' or a[:2]!=[200001,200008] or 200004 in a:return False
 for p in range(1,65):
  n=max(256,p*8)
  if len(a)>=n and all(a[-j]==a[-j-p] for j in range(1,n-p+1)):return True
 return False
plan=read(R/'plan.json')
U=set(read(P/'reference/deployment/data/f2_genes.json'))
idx={x.upper():x for x in U}
records=[]
for sid in plan['order']:
 root=R/'inputs'/sid
 labels=read(root/'labels.json')
 ctx=read(root/'context.json')
 ctx['phenotype']=ctx['phenotype'].removesuffix('.')
 q=load_objective_prompt('biogrid_ranking_prompt').format(**ctx)
 screen=screen_from_example(dict(ctx,question=q,split='test',relevance_genes=labels['genes'],hit=labels['hits']))
 H={g for g,b in zip(screen.genes,screen.hits) if b}
 library=set(screen.genes)
 def messages(arm,h):
  acq=LLMSingleAcquisition(reveal_labels=arm=='real')
  system,user,count=acq._build_prompt(h,100,screen.context())
  assert count==100
  return [dict(role='system',content=system),dict(role='user',content=user)]
 assert read(R/'checks'/sid/'first.json')==messages('real',[])==messages('hidden',[])
 print('Published prompt independently confirmed',sid,flush=True)
 for mode in plan['modes']:
  for policy in ['base','rl300']:
   for arm in ['real','hidden']:
    h=[];seen=set()
    for k in range(1,11):
     fb=arm if k>1 else 'shared'
     d=R/'results'/sid/mode/policy/fb/f'{k:02}'
     if not (d/'decision.json').exists():break
     a=read(d/'decision.json')
     assert (a['model'],a['arm'],a['mode'],a['screen'],a['turn'])==(policy,fb,mode,sid,k)
     assert len(a['attempts']) in (1,2)
     for j,attempt in enumerate(a['attempts']):
      f=d/str(j)
      r=binary(f/'request.json.gz')
      assert r['messages']==messages(arm,h)
      assert r['model']==plan['model' if policy=='base' else 'state']
      assert r['params']==dict(max_tokens=32768,stop=[200006],temperature=1.,seed=plan['seeds'][sid]+k-1+j*1000000,**plan['modes'][mode])
      if j:assert r==dict(first,params=dict(first['params'],seed=first['params']['seed']+1000000))
      else:first=r
      seq=binary(f/'sample.json.gz')['sequences'][0]
      assert key(r)==attempt['request'] and len(seq['tokens'])==attempt['tokens'] and seq['stop_reason']==attempt['stop']
      assert hascycle(seq)==bool(attempt['period'])
     first_seq=binary(d/'0/sample.json.gz')['sequences'][0]
     assert len(a['attempts'])==1+int(first_seq['stop_reason']=='length' and 200004 not in first_seq['tokens'])
     if seq['stop_reason']=='length':assert a['final']=='' and a['selected']==[]
     batch=[idx[x] for x in extract_gene_list(a['final']) if x in idx and idx[x] not in seen][:100]
     assert batch==a['selected'] and not seen.intersection(batch) and len(set(batch))==len(batch)
     assert (len(set(batch)&H),len(set(batch)&library))==(a['new_hits'],a['measured'])
     seen.update(batch)
     h.append(StepRecord(step=k,acquired_batch=batch,new_observations=[Observation(candidate=g,label={'hit':g in H}) for g in batch]))
     ef=enrichment_factor(list(seen),screen.genes,H,U,100*k)
     fh=fraction_of_hits(list(seen),screen.genes,H)
     cnt=classify_acquisitions(list(seen),screen.genes,H,U,100*k)
     s=a['summary']
     assert (s['measured'],s['hits'],s['missing_slots'])==(cnt.n_in_library,cnt.n_hits,cnt.n_unfilled)
     assert math.isclose(ef,s['enrichment']) and math.isclose(100*fh,s['recovery_pct'])
     if k==1 and arm=='hidden':continue
     records.append(dict(screen=sid,sampler=mode,policy=policy,feedback=fb,round=k,
       first_stop=a['attempts'][0]['stop'],retry=j,final_stop=seq['stop_reason'],final_period=attempt['period'],
       output_tokens=sum(x['tokens'] for x in a['attempts']),valid=a['measured'],new_hits=a['new_hits'],
       measured=s['measured'],hits=s['hits'],recovery_pct=fh*100,enrichment=ef))
if records:
 with open(R/'verified.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=records[0]); w.writeheader(); w.writerows(records)
print('Independent reference verification',len(records),'distinct decisions')
if '--final' in sys.argv:assert len(records)==152
