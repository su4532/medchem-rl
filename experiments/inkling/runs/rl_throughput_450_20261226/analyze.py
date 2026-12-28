"""Estimate timing tradeoffs. Does not sample models or predict recall."""
from pathlib import Path
from statistics import mean,median
from itertools import combinations
import json, csv
from collections import defaultdict
p=Path(__file__).resolve().parent
groups=json.loads((p/'timings.json').read_text())
assert [g['update'] for g in groups]==list(range(401,451))
rows=[]
strata=defaultdict(list)
for g in groups:
    lanes=g['lanes']
    turns=[a for lane in lanes for a in lane]
    end=sorted(l[-1][2] for l in lanes)
    assert end[0]>0 and len(lanes)==8
    longest=max(lanes,key=lambda l:l[-1][2])
    rows.append({**{k:v for k,v in g.items() if k!='lanes'},
        'assays':sum(a[6] for a in turns),'tokens':sum(a[3] for a in turns),
        'reasoning':sum(a[4] for a in turns),'cutoffs':sum(a[5] for a in turns),
        'responses':len(turns),'last_alone_seconds':end[-1]-end[-2],
        'slowest_has_most_tokens':int(longest==max(lanes,key=lambda l:sum(a[3] for a in l))),
        'total_lane_seconds':sum(end),'request_seconds':sum(a[1]-a[0] for a in turns),
        'slowest_request_seconds':sum(a[1]-a[0] for a in longest)})
    for lane in lanes:
        for i,a in enumerate(lane):
            strata[g['update'],i].append((a[4],a[1]-a[0]))
with (p/'updates.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def total(k):return sum(r[k] for r in rows)
wall=total('wall')
sample=total('sample')
print('seconds per update', {k:total(k)/len(rows) for k in ['wall','sample','ppo','other','last_alone_seconds']})
print('fraction', {k:total(k)/wall for k in ['sample','ppo','other']})
print('hours, updates/h, rollouts/h, assays/h',wall/3600,50*3600/wall,400*3600/wall,total('assays')*3600/wall)
print('total', {k:total(k) for k in ['responses','tokens','reasoning','assays','cutoffs','slowest_has_most_tokens']})
print('fraction reasoning, mean requests, slowest fetch fraction, PPO eliminated',total('reasoning')/total('tokens'),total('request_seconds')/sample,total('slowest_request_seconds')/sample,wall/(wall-total('ppo')))
print('ideal full occupancy at unchanged request times',wall/(wall-sample+total('total_lane_seconds')/8))
# Within-update and turn-index linear fit to approximate the variable response time.
x2=xy=0
for pairs in strata.values():
    xm,ym=map(mean,zip(*pairs))
    for x,y in pairs:
        x2+=(x-xm)**2
        xy+=(x-xm)*(y-ym)
slope=xy/x2
print('within step and turn seconds per reasoning token',slope)
for frac in [.10,.25,.5]:
    # Fixed histories and cutoffs, per-call savings bounded by request elapsed time.
    def new_time(l):
        return l[-1][2]-sum(min(a[1]-a[0],slope*frac*a[4]) for a in l)
    estimate=wall-sum(max(l[-1][2] for l in g['lanes'])-max(map(new_time,g['lanes'])) for g in groups)
    print('reasoning cut',frac,'minutes/step',estimate/3000,'updates/h',50*3600/estimate,'factor',wall/estimate)
for cap in [8192,12288]:
    lanes=[l for g in groups for l in g['lanes']]
    print('cap',cap,'rollouts with long committed action',sum(any(a[3]>cap and a[6] for a in l) for l in lanes))
# Replay one pair at a time from consecutive groups. The sample durations may
# change under concurrency. Keep all non-sampling costs for both groups.
pair_max=sum(max(a['sample'],b['sample']) for a,b in zip(groups[::2],groups[1::2]))
print('parallel, break-even sampling slowdown',sample/pair_max)
for slowdown in [1,1.25,1.5]:
    elapsed=wall-sample+pair_max*slowdown
    print('sampling multiplier',slowdown,'rollouts/hour',400*3600/elapsed,'updates/hour',25*3600/elapsed,'ratio',wall/elapsed)
