import json,gzip,re,sys,statistics,csv
from pathlib import Path
from collections import Counter
from tml_renderers import renderers
sys.path.insert(0,str(Path('reference/src').resolve()))
from assayloop.llm.parse_genes import extract_gene_list
decode=renderers.Inkling2(effort=0.05).tokenizer.decode
U=set(json.load(open('reference/deployment/data/f2_genes.json')))
L=set(json.load(open('screen-1985.json'))['relevance_genes'])
def read(p):return json.loads(p.read_text())
def analyze(exp):
 res=[]
 for model in ('base','rl300'):
  for arm in ('shared','real','hidden'):
   prior=set()
   if arm!='shared':
    first=Path(exp,model,'shared','01-summary.json')
    if not first.exists():continue
    prior.update(read(first)['selected'])
   for p in sorted(Path(exp,model,arm).glob('*summary.json')):
    r=read(p)
    seq=json.loads(gzip.decompress(p.with_name(p.name.replace('summary.json','sample.json.gz')).read_bytes()))['sequences'][0]
    ids=seq['tokens']
    resp=decode(ids)
    final_start='<|message_model|><|content_text|>'
    final_count=resp.count(final_start)+int(exp=='direct')
    final=r['final']
    parts=[x.strip().strip("'\"").upper() for x in re.split('[,;\\n]',final) if x.strip()]
    elig=U-prior
    orig=sum(x in L for x in r['selected'])
    parse=extract_gene_list(final)
    new=[x for x in parse if x in elig][:100]
    first100=[x for x in extract_gene_list(','.join(parts[:100])) if x in elig][:100]
    row=dict(exp=exp,model=model,arm=arm,turn=int(p.name[:2]),output_tokens=len(ids),cutoff=int(seq['stop_reason']=='length'),cut_before_final=int(seq['stop_reason']=='length' and not final_count),multiple_final=int(final_count>1),entries=len(parts),over=int(len(parts)>100),exact=int(len(parts)==100),occurrences_already_picked=sum(x in prior for x in parts[:100]),measured=orig,measured_first_100_filtered=sum(x in L for x in first100),measured_scan_all=sum(x in L for x in new),more_by_scanning=sum(x in L for x in new)-sum(x in L for x in first100),repeated_16token_fraction=round(1-len(set(tuple(ids[i:i+16]) for i in range(len(ids)-15)))/max(1,len(ids)-15),5))
    if exp=='genentech':assert new==r['selected']
    prior.update(r['selected'])
    res.append(row)
 if not res:return res
 for a in ['base','rl300','all']:
  g=[r for r in res if a=='all' or r['model']==a]
  if not g: continue
  print(exp,a,len(g),{k:sum(w[k] for w in g) for k in ['cutoff','cut_before_final','multiple_final','over','exact','measured','measured_scan_all','more_by_scanning']},'median token',statistics.median(r['output_tokens'] for r in g))
 return res
data=sum((analyze(exp) for exp in ['transfer','direct','genentech']),[])
with open('diagnostics.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=data[0].keys())
 w.writeheader();w.writerows(data)
