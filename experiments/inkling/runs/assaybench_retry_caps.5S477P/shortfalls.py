"""Account for each unused measurement slot, in a fixed order. No display of answers."""
import sys
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
from report import root,read,table_file,plan,screens,modes,policies,arms,H
ref=root.parent/'external_acquisition_check.WwIhiV'/'reference'
spec=spec_from_file_location('parser',ref/'src/assayloop/llm/parse_genes.py')
parser=module_from_spec(spec)
spec.loader.exec_module(parser)
idx={x.upper():x for x in read(ref/'deployment/data/f2_genes.json')}
reasons=['limit','short_list','unknown','previous','outside_library','measured']
rows=[]
for sid in plan['order']:
 for m in modes:
  for policy in policies:
   for fb in arms:
    seen=set()
    for k in range(1,H+1):
     arm=fb if k>1 else 'shared'
     path=Path('results')/sid/m/policy/arm/f'{k:02}'/'decision.json'
     if not path.exists():break
     d=read(path)
     parsed=parser.extract_gene_list(d['final'])
     legal=[idx[g] for g in parsed if g in idx]
     new=[g for g in legal if g not in seen][:100]
     assert new==d['selected']
     seen.update(new)
     if k==1 and fb=='hidden':continue
     limit=100 if d['attempts'][-1]['stop']=='length' else 0
     known=min(100,len(legal))
     count=min(100,len(parsed))
     r=dict(screen=sid,sampler=m,model=policy,feedback=arm,round=k,parsed=len(parsed),
          limit=limit,short_list=100-limit-count,unknown=count-known,previous=known-len(new),
          outside_library=len(new)-d['measured'],measured=d['measured'])
     assert min(r[k] for k in reasons)>=0 and sum(r[k] for k in reasons)==100
     rows.append(r)
if '--final' in sys.argv:assert len(rows)==152
summary=[]
for m in modes:
 for p in [*policies,'both']:
    a=[r for r in rows if r['sampler']==m and p in (r['model'],'both')]
    summary.append(dict(sampler=m,model=p,slots=len(a)*100,**{k:sum(r[k] for r in a) for k in reasons}))
table_file('shortfalls.csv',rows)
table_file('slot-accounting.csv',summary)
