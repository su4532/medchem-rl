from collections import Counter
import json,gzip,itertools,statistics,sys
from pathlib import Path
def read(p):return json.load(gzip.open(p))
def test(p,details=False):
 s=read(p)['sequences'][0]; ids=s['tokens'];n=len(ids)
 inp=sum((a['tokens'] for a in read(p.with_name(p.name.replace('sample','request')))['prompt']['chunks']),[])
 vals={}
 if details:
  for k in [32,128,512]:
   gram=set(tuple(ids[i:i+k]) for i in range(n-k+1))
   vals[k]=round(1-len(gram)/(n-k+1),4)
 k=16
 ingram=set(tuple(inp[i:i+k])for i in range(len(inp)-k+1))
 seen={};dist=Counter();flags=[];words=Counter();over=0
 for i in range(n-k+1):
  a=tuple(ids[i:i+k]);prior=seen.get(a)
  if prior!=None:dist[i-prior]+=1
  over+=a in ingram
  flags.append(int(prior!=None))
  words[a]+=1
  seen[a]=i
 runs=[]
 for lag,cnt in dist.most_common(18):
  best=0;start=None
  for i in range(n-lag):
   if ids[i+lag]==ids[i]:
    if start==None:start=i
    if i-start+1>best:
     best=i-start+1;idx=start
   else:start=None
  runs.append((best,lag,idx,idx+best+lag,cnt,round(1+best/lag,2)))
 output=dict(arm='/'.join(p.parts[1:3]),turn=int(p.name[:2]),end=s['stop_reason'],tokens=n,windows=len(flags),repeated=sum(flags),pct=round(100*sum(flags)/len(flags),2),in_prompt=over,max_freq=max(words.values()),longest=max(runs,default=None),most_copies=max(runs,key=lambda x:x[-1],default=None),peak_shift=dist.most_common(1),blocks=[round(100*statistics.mean(flags[i:i+2048])) for i in range(0,len(flags),2048)])
 if details:
  print(output,vals)
  print('long runs sorted by length',sorted(runs,reverse=True)[:4],'nearest lag',dist.most_common(4))
 return output
if __name__=='__main__':
 results=[]
 for p in sorted(Path('genentech').glob('*/*/*-sample.json.gz')):
  details=bool(str(p) in ['genentech/base/hidden/06-sample.json.gz','genentech/base/real/04-sample.json.gz'])
  results.append(test(p,details))
 for end in ['stop','length']:
  a=[i['pct'] for i in results if i['end']==end]
  if a:print(end,len(a),min(a),statistics.median(a),max(a))
 Path('repetition.json').write_text(json.dumps(results,indent=1))
