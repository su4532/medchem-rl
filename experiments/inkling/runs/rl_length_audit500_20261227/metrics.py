import statistics as st,json,math
from collections import namedtuple,Counter,defaultdict
from pathlib import Path
from statistics import mean,median
T=namedtuple('T','mode step lag target lane turn assay total think show cut ok E adv cost applied hit')
H=namedtuple('H','step target lane turn assay total think show cut ok rep budget used E hits hit')
train=[T(*a) for a in json.loads(Path('training.json').read_bytes())]
held=[H(*a) for a in json.loads(Path('heldout.json').read_bytes())] if Path('heldout.json').exists() else []
def calc(rows):
 f=[x for x in rows if x.turn==0]
 c=[x for x in rows if x.cut]
 a=[x for x in rows if x.ok]
 return dict(n=len(rows),roll=len(f),cut=len(c),avg=round(mean(x.think for x in rows)),median=round(median(x.think for x in rows)),okmean=round(mean(x.think for x in a)),okmedian=round(median(x.think for x in a)),visible=round(mean(x.show for x in a),1),firstmean=round(mean(x.think for x in f)),firstmed=round(median(x.think for x in f)),firstcut=sum(x.cut for x in f),longok=sum(x.think>8192 for x in a),n_ok=len(a))
def split(mode,a,b):
 return [x for x in train if x.mode==mode and a<=x.step<=b]
if __name__=='__main__':
 for mode,ranges in [('sync8',[(401,408),(411,426),(427,442),(443,450)]),('async16',[(451,458)]),('async32',[(a,a+3) for a in range(451,499,4)]+[(499,500)])]:
  for a,b in ranges:
   v=split(mode,a,b)
   print(mode,a,*calc(v).values())
 for t in [0,300,400,450,500]:
  v=[x for x in held if x.step==t]
  if not v:continue
  print('eval',t,calc(v),'longest',max(x.think for x in v),'cutoff thinking only',sum(x.cut and not x.show for x in v),'dup >.50',sum(x.rep>.5 for x in v),'duplicate median cutoff',median(x.rep for x in v if x.cut) if any(x.cut for x in v) else 0)
