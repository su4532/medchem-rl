"""Check short, contiguous exact token cycles in saved answers. Uses no model calls."""
from pathlib import Path
from collections import Counter
import numpy as np
import gzip, json, csv
def loops(tokens):
 # Each run of identical token IDs at a lag p joins a string with an exact copy of itself.
 # Require >=8 repeats and at least 128 tokens, for periods 1..64. The smallest
 # period wins when a run can be described equally well by several periods.
 a=np.asarray(tokens,dtype=np.int32)
 runs=[]
 for p in range(1,min(len(a),65)):
  if p*8>len(a):break
  eq=a[p:]==a[:-p]
  changes=np.flatnonzero(np.diff(np.r_[False,eq,False])).reshape((-1,2))
  for start,end in changes[changes[:,1]-changes[:,0]+p>=max(128,8*p)].tolist():
   stop=end+p
   assert tokens[start:stop]==(tokens[start:start+p]*((stop-start)//p+1))[:stop-start]
   runs.append((start,stop,p))
 return sorted(runs,key=lambda v:(v[0]-v[1],v[2]))
assert not loops([1,2,3]*15) and not loops([5,6]*63) and not loops(list(range(4000)))
assert loops([0]+[1,2]*64+[-1])[0]==(1,129,2)
assert loops([0]*128)[0]==(0,128,1)
assert not loops(list(range(23))*7)
rows=[]
for exp in ['transfer','direct','genentech']:
 for f in sorted(Path(exp).glob('*/*/*-sample.json.gz')):
  seq=json.loads(gzip.decompress(f.read_bytes()))['sequences'][0]
  tokens=seq['tokens']; n=len(tokens)
  regions=loops(tokens)
  start,stop,p=regions[0] if regions else (0,0,0)
  n16=n-15
  unique=len({tuple(tokens[i:i+16])for i in range(n16)})
  rows.append(dict(experiment=exp,model=f.parts[1],feedback=f.parts[2],round=int(f.name[:2]),tokens=n,cutoff=int(seq['stop_reason']=='length'),repeated_16_windows=n16-unique,all_16_windows=n16,exact_run=int(p>0),first_token=start+1 if p else 0,last_token=stop,period=p,full_repeats=(stop-start)//p if p else 0,span=stop-start,ends_at_cap=int(p>0 and stop==n and seq['stop_reason']=='length')))
with open('exact-runs.csv','w',newline='') as out:
 w=csv.DictWriter(out,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
for exp in ['transfer','direct','genentech']:
 for m in ['base','rl300']:
  subset=[r for r in rows if r['experiment']==exp and r['model']==m]
  print(exp,m,len(subset),'cutoffs',sum(x['cutoff']for x in subset),'loops at cap',sum(x['ends_at_cap']for x in subset),'loops completed',sum(x['exact_run']for x in subset if not x['cutoff']),'any',sum(x['exact_run'] for x in subset),'loop tokens',sum(x['span'] for x in subset))
  if exp=='genentech':
   for x in subset:
    if x['cutoff']:print('  ',x['feedback'],x['round'],x['period'],x['full_repeats'],x['span'],x['last_token'])
