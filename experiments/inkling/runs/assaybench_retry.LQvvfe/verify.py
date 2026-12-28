"""Independent offline check, using the released AssayBench package."""
from pathlib import Path
import csv,json,math,hashlib,gzip,sys
from collections import Counter
OUT=Path(__file__).resolve().parent
P=OUT.parent/'external_acquisition_check.WwIhiV'
O=P/'genentech'
sys.path.append(str(P/'reference/src'))
from assayloop.acquisitions.llm_single_acq import LLMSingleAcquisition
from assaybench.core.types import Observation,StepRecord
from assaybench.utils.prompt_loaders import load_objective_prompt
from assaybench.data.screens import screen_from_example
from assayloop.llm.parse_genes import extract_gene_list
from assaybench.benchmark.sequential import enrichment_factor,fraction_of_hits,classify_acquisitions

def read(p):return json.loads(p.read_text())
def zipped(p):return json.loads(gzip.decompress(p.read_bytes()))
def key(d):return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def emit(p,records):
 if not records:return
 with open(OUT/p,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=records[0])
  w.writeheader()
  w.writerows(records)

plan=read(OUT/'plan.json')
s=read(P/'screen-1985.json')
c=read(P/'context-1985.json')
c['phenotype']=c['phenotype'].removesuffix('.')
q=load_objective_prompt('biogrid_ranking_prompt').format(**c)
screen=screen_from_example(dict(s,question=q,split='test'))
U=set(read(P/'reference/deployment/data/f2_genes.json'))
H={g for g,b in zip(screen.genes,screen.hits) if b}
L=set(screen.genes)
assert len(H)==216 and len(U)==21147
idx={g.upper():g for g in U}
def cycle(seq):
 if seq['stop_reason']!='length':return False
 ids=seq['tokens']
 if ids[:2]!=[200001,200008] or any(t>=200000 and t!=200008 for t in ids[2:]):return False
 for p in range(1,65):
  span=max(256,8*p)
  if len(ids)>=span and all(ids[-j]==ids[-j-p] for j in range(1,span-p+1)):return True
 return False

def check_one(folder,model,arm,k,h,seen):
 r=read(folder/f'{k:02}-summary.json')
 rq=zipped(folder/f'{k:02}-request.json.gz')
 sysmsg,user,count=LLMSingleAcquisition(reveal_labels=arm!='hidden')._build_prompt(h,100,screen.context())
 assert rq['messages']==[dict(role='system',content=sysmsg),dict(role='user',content=user)] and count==100
 assert rq['params']==dict(max_tokens=32768,seed=85748200+k-1,top_k=20,top_p=.95,temperature=1.,stop=[200006])
 assert rq['model']==plan['source']['base' if model=='base' else 'trained']
 raw=zipped(folder/f'{k:02}-sample.json.gz')
 first=raw
 if 'attempts' in r:
  a=r['attempts']
  assert len(a) in (1,2)
  assert key(rq)==a[0]['key'] and a[0]['seed']==rq['params']['seed']
  old=O/model/('shared' if k==1 else arm)
  assert (rq==zipped(old/f'{k:02}-request.json.gz'))==(a[0]['origin']=='frozen')
  if a[0]['origin']=='frozen':first=zipped(old/f'{k:02}-sample.json.gz')
  else:
   loc=OUT/'cache'/key(rq)
   first=zipped(loc/'sample.json.gz')
   assert zipped(loc/'request.json.gz')==rq
  assert cycle(first['sequences'][0])==(len(a)==2)
  if len(a)==2:
   new=zipped(folder/f'{k:02}-retry-request.json.gz')
   assert new==dict(rq,params=dict(rq['params'],seed=86748200+k-1))
   assert a[1]['key']==key(new) and a[1]['seed']==new['params']['seed']
   loc=OUT/'cache'/key(new)
   assert new==zipped(loc/'request.json.gz') and raw==zipped(loc/'sample.json.gz')
  else:assert first==raw
  for log,res in zip(a,[first,raw][:len(a)],strict=True):
   seq=res['sequences'][0]
   assert len(seq['tokens'])==log['tokens'] and seq['stop_reason']==log['stop'] and cycle(seq)==bool(log['period'])
  assert sum(t['tokens'] for t in a)==r['all_tokens']
 assert r['stop']==raw['sequences'][0]['stop_reason'] and r['tokens']==len(raw['sequences'][0]['tokens'])
 if r['stop']=='length':assert not r['final'] and not r['selected']
 batch=[idx[x] for x in extract_gene_list(r['final']) if x in idx and idx[x] not in seen][:100]
 assert batch==r['selected'] and not seen.intersection(batch) and len(batch)==len(set(batch))
 cumulative=seen.union(batch)
 ef=enrichment_factor(list(cumulative),screen.genes,H,U,100*k)
 frac=fraction_of_hits(list(cumulative),screen.genes,H)
 cnt=classify_acquisitions(list(cumulative),screen.genes,H,U,100*k)
 assert math.isclose(ef,r['summary']['enrichment']) and math.isclose(frac*100,r['summary']['recovery_pct'])
 assert cnt.n_hits==r['summary']['hits'] and cnt.n_in_library==r['summary']['measured']
 row=dict(model=model,feedback=arm if k!=1 else 'shared',turn=k,first_stop=first['sequences'][0]['stop_reason'],
          first_loop=int(cycle(first['sequences'][0])),retry=len(r.get('attempts',[None]))-1,
          final_stop=r['stop'],final_loop=int(cycle(raw['sequences'][0])),selected=len(batch),measured=len(set(batch)&L),
          usable=int(len(set(batch)&L)>0),new_hits=len(set(batch)&H),total_measured=cnt.n_in_library,total_hits=cnt.n_hits,
          recall=frac*100,enrichment=ef,first_tokens=len(first['sequences'][0]['tokens']),all_tokens=r.get('all_tokens',r['tokens']))
 return row,StepRecord(step=k,acquired_batch=batch,new_observations=[Observation(candidate=g,label={'hit':g in H}) for g in batch])

def verify(folder,root):
 records=[]; probes=[]; overall=[]
 for model in ['base','rl300']:
  for arm in ['real','hidden']:
   h=[];seen=set();path=[]
   for k in range(1,11):
    fb='shared' if k==1 else arm
    f=root/model/fb
    if not (f/f'{k:02}-summary.json').exists():break
    summary,step=check_one(f,model,arm,k,h,seen)
    if k>1 or arm=='real':records.append(summary)
    path.append(summary)
    if folder=='original' and summary['first_loop']:
     g=OUT/'fixed'/model/fb
     if (g/f'{k:02}-summary.json').exists():
      probe,_=check_one(g,model,arm,k,h,seen)
      assert probe['retry']==1 and probe['first_loop']
      probes.append(probe)
    h.append(step)
    seen.update(step.acquired_batch)
   if path:
    last=path[-1]
    overall.append(dict(protocol=folder,model=model,feedback=arm,rounds=len(path),usable=sum(r['usable'] for r in path),
               retries=sum(r['retry'] for r in path),measured=last['total_measured'],hits=last['total_hits'],recall=last['recall'],enrichment=last['enrichment']))
 print(folder,'calls',len(records),'nonempty',sum(r['usable'] for r in records),'stops',Counter(r['final_stop'] for r in records),'retries',sum(r['retry'] for r in records),'output',sum(r['all_tokens'] for r in records))
 emit(folder+'-rounds.csv',records)
 if probes:emit('fixed-retries.csv',probes)
 return overall,records,probes
old,orig,probes=verify('original',O)
new,results,_=verify('retry',OUT/'branches')
emit('comparison.csv',old+new)
print('original screen reattempts',len(probes),'nonempty',sum(r['usable'] for r in probes))
for x in old+new:print(x['protocol'],x['model'],x['feedback'],x['rounds'],x['usable'],x['retries'],x['measured'],x['hits'],round(x['enrichment'],3))
if '--final' in sys.argv:
 assert len(orig)==len(results)==38 and len(probes)==7 and len(new)==4 and all(p['rounds']==10 for p in new)
 assert {tuple(t) for t in plan['original_loops']}=={(r['model'],r['feedback'],r['turn']) for r in probes}
 assert len(set((r['model'],r['feedback'],r['turn']) for r in results))==38
 print('Verified complete trajectories and reattempts.')
