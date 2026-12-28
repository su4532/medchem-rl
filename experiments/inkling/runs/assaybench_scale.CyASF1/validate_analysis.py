"""Cross-check aggregate summaries using only the independently rescored requests."""
from pathlib import Path
import csv,math
from report import root,plan,screens,modes,policies,arms,H,read
def rows(filename):
    with open(filename) as f:return list(csv.DictReader(f))
r=rows('verified.csv')
d={(x['screen'],x['sampler'],x['policy'],x['feedback'],int(x['round'])):x for x in r}
assert len(r)==len(d)==494
s=read('status.json')
assert s['completed_trajectories']==len(s['trajectories'])==52 and s['state']=='Verified'
for t in s['trajectories']:
    p=(t['screen'],t['mode'],t['model'])
    trajectory=[d[(*p,'shared' if k==1 else t['feedback'],k)] for k in range(1,H+1)]
    assert t['hits']==sum(int(a['new_hits']) for a in trajectory)
    assert t['measured']==sum(int(a['valid']) for a in trajectory)
    assert t['usable']==sum(int(a['valid'])>0 for a in trajectory)
    assert math.isclose(float(trajectory[-1]['enrichment']),t['enrichment'])
for slots in rows('slot-accounting.csv'):
    subset=[x for x in r if slots['sampler']==x['sampler'] and slots['model'] in ('both',x['policy'])]
    assert int(slots['measured'])==sum(int(x['valid']) for x in subset)
    assert int(slots['slots'])==len(subset)*100==sum(int(slots[k]) for k in ('limit','short_list','unknown','previous','outside_library','measured'))
for mode in modes:
    pieces=[x for x in r if x['sampler']==mode]
    m=s['by_sampler'][mode]
    assert len(pieces)==m['decisions']==494
    assert sum(int(x['valid'])>0 for x in pieces)==m['usable']
    assert sum(int(x['valid']) for x in pieces)==m['measured']
    assert sum(int(x['output_tokens']) for x in pieces)==m['tokens']
    assert sum(int(x['retry']) for x in pieces)==m['retries']
    assert sum(int(x['retry']) and int(x['valid'])>0 for x in pieces)==m['rescued']
    assert sum(x['final_stop']=='length' for x in pieces)==m['final_cutoffs']
    for metric in ('hits','recovery_pct','enrichment'):
        avg=0
        for screen in plan['order']:
            row=next(x for x in s['comparisons'] if (x['screen'],x['mode'])==(screen,mode))
            def value(policy,arm):return float(d[screen,mode,policy,arm,H][metric])
            diff=(value('rl300','real')-value('base','real'))-(value('rl300','hidden')-value('base','hidden'))
            assert math.isclose(row['diff_'+metric],diff,abs_tol=1e-10)
            avg+=diff/len(screens)
        row=next(x for x in s['comparisons'] if (x['screen'],x['mode'])==('mean',mode))
        assert math.isclose(row['diff_'+metric],avg,abs_tol=1e-10)
print('Aggregate results agree with the independent reference scores.')
