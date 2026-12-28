"""Validate each saved round with assaybench 0.2.1, including the mask."""
import json,csv,io,zipfile,hashlib,gzip,math
from pathlib import Path
from assaybench.benchmark import sequential as official
from importlib.metadata import version
def read(p):return json.loads(Path(p).read_text())
def unpack(p):return json.loads(gzip.decompress(p.read_bytes()))
s=read('screen-1985.json')
L=set(s['relevance_genes'])
H={g for g,h in zip(s['relevance_genes'],s['hit'],strict=True) if h}
assert len(L)==18873 and len(H)==216
assert version('assaybench')=='0.2.1'
with zipfile.ZipFile(next(Path('.').glob('assaybench-0.2.1*.whl'))) as z:
 U={x['Approved symbol'] for x in csv.DictReader(io.StringIO(z.read('assaybench/data/hgnc/all_genes.tsv').decode()),delimiter='\t')}
import sys
T=Path('direct') if '--direct' in sys.argv else Path('transfer')
P=read(T/'plan.json')
assert P['input']==hashlib.sha256(Path('screen-1985.json').read_bytes()).hexdigest()
res=[];systems=set()
for model in ('base','rl300'):
 for branch in ('real','hidden'):
  path=[]
  for t in range(1,11):
   folder=T/model/('shared' if t==1 else branch)
   key=folder/f'{t:02}-summary.json'
   if not key.exists():break
   a=read(key)
   req=unpack(folder/f'{t:02}-request.json.gz')
   systems.add(req['messages'][0]['content'])
   assert req['params']['seed']==P['seed']+t-1
   assert req['params']['max_tokens']==8192 and req['params']['temperature']==1
   assert req['model']==P['base' if model=='base' else 'trained']
   txt=req['messages'][1]['content'].splitlines()
   assert len(req['messages'])==2 and txt[0]==f'Round {t} of 10. Select 100 additional genes.'
   assert len(txt)==(1 if t==1 else 2+len(path)*(4 if branch=='real' else 1))
   if branch=='hidden':
    assert not any(x.startswith(('Hits:','Unavailable:')) for x in txt)
   for j,g in enumerate(path):
    assert 'Round '+str(j+1)+' selections: '+','.join(g) in txt
    if branch=='real':
     assert txt[3+j*4]=='Hits: '+(','.join(k for k in g if k in H) or 'none')
     assert txt[4+j*4]=='Unavailable: '+(','.join(k for k in g if k not in L) or 'none')
   path.append(a['selected'])
   G=sum(path,[])
   assert len(set(G))==len(G) and len(path[-1])<=100
   ef=official.enrichment_factor(G,L,H,U,100*t)
   recall=official.fraction_of_hits(G,L,H)
   counts=official.classify_acquisitions(G,L,H,U,100*t)
   assert math.isclose(ef,a['summary']['enrichment']) and math.isclose(recall*100,a['summary']['recovery_pct'])
   assert a['summary']['hits']==counts.n_hits
   res.append(dict(model=model,feedback=branch,round=t,slots=t*100,generated=a['raw_count'],valid_this_round=len(set(path[-1])&L),new_hits=len(set(path[-1])&H),cumulative_measured=counts.n_in_library,cumulative_hits=counts.n_hits,recovery_pct=100*recall,enrichment=ef,cumulative_unfilled=counts.n_unfilled,unknown=counts.n_out_of_universe,unmeasured_symbols=counts.n_out_library_in_universe,output_tokens=a['tokens'],stop=a['stop']))
  if path: print(model,branch,'rounds',len(path),'hits',counts.n_hits,'measured',counts.n_in_library,'enrichment',round(ef,2))
assert len(systems)==1
with open(T/'rounds.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=res[0].keys())
 w.writeheader()
 w.writerows(res)
print('Rounds verified including shared first decisions',len(res))
