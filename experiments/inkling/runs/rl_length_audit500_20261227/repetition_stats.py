from metrics import *
R=namedtuple('R','mode step target lane turn total think cut dup alldup period pre128 nll')
C=namedtuple('C','step target lane turn total limited outside kl lag cut')
def read(name):return json.loads(Path(name+'.json').read_bytes()) if Path(name+'.json').exists() else []
def key(x):return x.step,x.target,x.lane,x.turn
def flag(x):return x.dup>0.5*max(min(x.think,1024)-15,1)
def ratio(x):return x.dup/max(1,min(x.think,1024)-15)
def agg(x):return x.alldup/max(1,x.think-15)
v=[R(*a) for a in read('repheld')]
z=[R(*a) for a in read('reptrain')]
cl=[C(*a) for a in read('clipstats')]
links={key(x):x for x in held}
for x in v:
 y=links[key(x)]
 assert (y.cut,y.total,y.think)==(x.cut,x.total,x.think)
trained={(x.mode,)+key(x):x for x in train}
def get(r):return trained[(r.mode,)+key(r)]
for x in z:
 y=get(x)
 assert (y.cut,y.total,y.think)==(x.cut,x.total,x.think)
for x in cl:
 y=trained[('async32',)+key(x)]
 assert x.total==y.total and y.applied!=0 and y.cut==x.cut
def show(rows):
 if not rows:return
 print(len(rows),'flagged',sum(flag(x) for x in rows),'dup end %',round(100*median(ratio(x) for x in rows),2),'median present anywhere %',round(median(agg(x) for x in rows)*100,1), 'long contiguous end',sum(x.pre128>0 for x in rows),'tandem',sum(x.period>0 for x in rows), 'median nll',round(median(x.nll for x in rows),3))
if __name__=='__main__':
 for step in [300,450,500]:
  r=[x for x in v if x.step==step]
  print(step)
  for w in [r,[x for x in r if x.cut],[x for x in r if not x.cut],[x for x in r if x.turn==0]]:show(w)
  if r: print('periods',Counter(x.period for x in r if x.cut).most_common(10),'avg bytes no dup',round(mean(x.think-x.alldup for x in r)),round(mean(x.alldup for x in r)))
 for lo,hi in [(451,458),(459,500),(483,500)]:
  print('clip',lo,hi)
  for cut in [1,0]:
   w=[x for x in cl if lo<=x.step<=hi and x.lag==1 and x.cut==cut]
   print('cut',cut,len(w),round(100*sum(t.limited for t in w)/sum(t.total for t in w),2),round(sum(t.kl*t.total for t in w)/sum(t.total for t in w),6))
 if z:
  for mode,lo,hi in [('sync8',443,450),('async16',451,458),('async32',451,458),('async32',459,500),('async32',483,500)]:
   print(mode,lo,hi)
   rows=[x for x in z if x.mode==mode and lo<=x.step<=hi]
   for w in [rows,[x for x in rows if x.cut],[x for x in rows if not x.cut]]:show(w)
   print('flags by advantage',Counter(('cut' if x.cut else 'uncut', 'pos' if get(x).applied>0 else ('zero' if get(x).applied==0 else 'neg')) for x in rows if flag(x)))
