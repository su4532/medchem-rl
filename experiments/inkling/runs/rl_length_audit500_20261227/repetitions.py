"""Only aggregate token metadata is returned. Compare repeated sequences inside each response."""
import gzip,hashlib,json,math,sys
from array import array
from pathlib import Path
from collections import Counter
W=Path.cwd()
A=W/'rl_async32_450_20261227'
S=W/'rl_length_from400_20261226'
O=W/'rl_multitarget20_ppo400_20261223'
def read(p):return json.loads(p.read_bytes())
stats=[]
def analyze(f,mode,step,target,j,k,cut,think=None):
 r=json.loads(gzip.decompress(f.read_bytes()))['sequences'][0]
 t=r['tokens']
 assert (r['stop_reason']=='length')==bool(cut) and len(t)==len(r['logprobs'])
 model,ct,end=200001,200008,200010
 start=next((i+1 for i in range(1,len(t)) if t[i]==ct and t[i-1]==model),None)
 if start:
  until=t.index(end,start) if end in t[start:] else len(t)
  seq=t[start:until]
 else: seq=[]
 if think is None or len(seq)!=think:
  seq=[];inside=False
  for pos,x in enumerate(t):
   if x in [200008,200004] and pos and t[pos-1]==200001:inside=x==ct
   elif x in [end,200006,model]:inside=False
   elif inside:seq.append(x)
  assert think is None or len(seq)==think
 n=len(seq)
 a=array('I',seq).tobytes()
 def counts(L):
  start=max(0,n-L)*4
  size=min(n,L)-15
  if size<1:return 0
  return size-len({a[i:i+64] for i in range(start,len(a)-60,4)})
 dup=counts(1024)
 all_dup=counts(n)
 # Repeating block at the very end. Require that at least 256 terminal tokens match the previous sequence at a lag d <= 256.
 cyc=0
 if n>=512:
  for d in range(1,257):
   if a[-1024:]==a[-1024-4*d:-4*d]:
    cyc=d;break
 # For each token in the final 1024 thinking tokens, compare with the token one candidate period earlier.
 # Count nonoverlapping, immediately repeated 128+ token spans for a phase-independent diagnostic.
 lag=0
 if n>=256:
  tail=a[-4096:]
  last=tail[-512:]
  p=tail.rfind(last,0,len(tail)-512)
  if p>=0 and p%4==0:lag=(len(tail)-512-p)//4
 lp=r['logprobs'][-1024:]
 stats.append([mode,step,target,j,k,len(t),n,int(cut),dup,all_dup,cyc,lag,round(-sum(lp)/len(lp),6)])
def group(path,mode,step):
 m=read(path/'metrics.json')
 data=read(path/'applied.json')
 for j,lane in enumerate(data):
  for k,r in enumerate(lane):
   analyze(path/f'sample-{j:02d}'/f'raw-{k:03d}.json.gz',mode,step,m['target'],j,k,r['cutoff'],r['reasoning'])
def ev():
 for step,root in [(500,A/'heldout'),(450,S/'results'),(300,O/'results')]:
  d=root/'evaluation'/f'update-{step}'
  for target in read(A/'heldout/plan.json')['targets']:
   for j,e in enumerate(read(d/target/'summary.json')['episodes']):
    for k in range(e['turns']):
     analyze(d/target/f'sample-{j:02d}'/f'raw-{k:03d}.json.gz','eval',step,target,j,k,e['termination']=='output_limit' and k+1==e['turns'])
  print('checked',step,len(stats),file=sys.stderr,flush=True)
def train():
 root=S/'results'
 session=read(root/'resume.json')['checkpoint'].split('/')[2].replace(':','-')
 for i in range(454,462):
  group(root/f'sessions/{session}/group-{i:03d}','sync8',i-11)
 for mode,root in [('async16',W/'rl_async_guard_450_20261226/pilot')]+[('async32',A/n) for n in ('stage1','stage2','main')]:
  for rel in read(root/'resume.json')['committed']:
   path=root/rel
   m=read(path/'metrics.json')
   paths=[path] if mode=='async16' else [path/f"group-{g['index']:02d}" for g in m['groups']]
   for p in paths:group(p,mode,m['updates'])
   if m['updates']%8==2:print('checked',mode,m['updates'],len(stats),file=sys.stderr,flush=True)
if sys.argv[1]=='repheld':ev()
else:train()
print(json.dumps(stats))
