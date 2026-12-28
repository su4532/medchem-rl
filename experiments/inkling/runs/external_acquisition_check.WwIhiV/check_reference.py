from pathlib import Path
import json,sys,gzip,math,csv
sys.path.append(str(Path('reference/src').resolve()))
from assayloop.acquisitions.llm_single_acq import LLMSingleAcquisition
from assaybench.core.types import Observation,StepRecord
from assaybench.utils.prompt_loaders import load_objective_prompt
from assaybench.data.screens import screen_from_example
from assayloop.llm.parse_genes import extract_gene_list
from assaybench.benchmark.sequential import enrichment_factor,fraction_of_hits, classify_acquisitions
def read(path):return json.loads(Path(path).read_text())
def binary(path):return json.loads(gzip.decompress(path.read_bytes()))
s=read('screen-1985.json')
c=read('context-1985.json')
c['phenotype']=c['phenotype'].removesuffix('.')
q=load_objective_prompt('biogrid_ranking_prompt').format(**c)
screen=screen_from_example(dict(s,question=q,split='test'))
U=set(read('reference/deployment/data/f2_genes.json'))
H={g for g,b in zip(screen.genes,screen.hits) if b}
assert len(H)==216 and len(U)==21147
idx={g.upper():g for g in U}
def messages(b,h):
 acq=LLMSingleAcquisition(reveal_labels=b!='hidden')
 sysmsg,content,count=acq._build_prompt(h,100,screen.context())
 assert count==100
 return [dict(role='system',content=sysmsg),dict(role='user',content=content)]
assert messages('real',[])==messages('hidden',[])
assert messages('real',[])==read('first-round.json')
print('Reference user and system messages agree exactly.')
T=Path('genentech')
rows=[]
for model in ('base','rl300'):
 for branch in ('real','hidden'):
  h=[];seen=set()
  for k in range(1,11):
   f=T/model/('shared' if k==1 else branch)
   rq=f/f'{k:02}-request.json.gz'
   if not rq.exists():break
   data=binary(rq)
   assert data['messages']==messages(branch,h)
   assert (data['params']['temperature'],data['params']['top_p'],data['params']['top_k'],data['params']['max_tokens'])==(1.0,0.95,20,32768)
   assert data['params']['seed']==85748200+k-1
   file=f/f'{k:02}-summary.json'
   if not file.exists():break
   rec=read(file)
   candidates=[idx[g]for g in extract_gene_list(rec['final']) if g in idx and idx[g] not in seen]
   batch=candidates[:100]
   assert batch==rec['selected']
   seen.update(batch)
   h.append(StepRecord(step=k,acquired_batch=batch,new_observations=[Observation(candidate=g,label={'hit':g in H}) for g in batch]))
   ef=enrichment_factor(list(seen),screen.genes,H,U,100*k)
   fh=fraction_of_hits(list(seen),screen.genes,H)
   counts=classify_acquisitions(list(seen),screen.genes,H,U,100*k)
   assert math.isclose(ef,rec['summary']['enrichment']) and math.isclose(fh*100,rec['summary']['recovery_pct'])
   rows.append(dict(model=model,feedback=branch,round=k,slots=100*k,generated=rec['raw_count'],valid_this_round=len(set(batch)&set(screen.genes)),new_hits=len(set(batch)&H),cumulative_measured=counts.n_in_library,cumulative_hits=counts.n_hits,recovery_pct=100*fh,enrichment=ef,cumulative_unfilled=counts.n_unfilled,unknown=counts.n_out_of_universe,unmeasured_symbols=counts.n_out_library_in_universe,output_tokens=rec['tokens'],stop=rec['stop']))
  if h:print(model,branch,len(h),'rounds',len(seen),'selections',counts.n_in_library,'measured',counts.n_hits,'hits',round(ef,2),'x')
if rows:
 with open(T/'rounds.csv','w',newline='') as out:
  w=csv.DictWriter(out,fieldnames=rows[0].keys())
  w.writeheader();w.writerows(rows)
