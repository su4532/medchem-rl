"""Read saved training metrics on training-host. No service or SDK calls."""
from pathlib import Path
from statistics import mean,median
import json
def read(f):return json.loads(f.read_bytes())
r=Path("results")
state=read(r/'resume.json')
assert state['updates']==450 and state['groups']==461
model=state['checkpoint'].split('/')[2]
base=r/'sessions'/model.replace(':','-')
status=[json.loads(l) for l in Path('worker.log').read_text().splitlines() if l.startswith('{"phase"')]
samp,train,end=[[row for row in status if row['phase']==k] for k in ['sampling_training','updating','trained_group']]
assert len(samp)==len(end)==len(train)==50
stop=next(row['at'] for row in status if row['phase']=='evaluating')
out=[]
for i,(s,t,e) in enumerate(zip(samp,train,end,strict=True)):
    group=412+i
    p=base/f'group-{group:03d}'
    m=read(p/'metrics.json')
    assert m['group']==s['group']==t['group']==e['group']==group
    assert m['target']==s['target']==t['target']==e['target']
    assert m['updates']==i+401 and m['signal']
    assert read(p/'native-ppo.json')['pipeline_depth']==4
    assert e['sampling_seconds']==m['sampling_seconds'] and e['updating_seconds']==m['updating_seconds']
    wall=(samp[i+1]['at'] if i+1<len(samp) else stop) - s['at']
    assert wall>=m['sampling_seconds']+m['updating_seconds']
    lanes=[]
    for j,lane in enumerate(read(p/'applied.json')):
        d=p/f'sample-{j:02d}'
        res=read(d/'result.json')
        assert res['behavior_version']==model+'/update-'+str(i+400)
        assert len(lane)==res['turns'] and sum(a['generated'] for a in lane)==res['output_tokens']
        tm=lambda k,f:round((d/f'{k}-{f:03d}.json.gz').stat().st_mtime-s['at'],4)
        turns=[]
        for k,a in enumerate(lane):
            start,raw,done=[tm(x,k) for x in ['request','raw','turn']]
            assert -.01<=start<=raw<=done<=m['sampling_seconds']+1.
            if k:assert start>=turns[-1][2]-.01
            turns.append([start,raw,done,a['generated'],a['reasoning'],int(a['cutoff']),int(a['committed'])])
        lanes.append(turns)
    assert len(lanes)==8
    assert abs(max(x[-1][2] for x in lanes)-m['sampling_seconds'])<1
    assert m['total_tokens']==sum(a[3] for lane in lanes for a in lane)
    out.append(dict(update=401+i,target=s['target'],wall=wall,sample=m['sampling_seconds'],ppo=m['updating_seconds'],other=wall-m['sampling_seconds']-m['updating_seconds'],assays_per_lane=s['new_assays'],chunks=t['chunks'],lanes=lanes))
print(json.dumps(out,separators=(',',':')))
