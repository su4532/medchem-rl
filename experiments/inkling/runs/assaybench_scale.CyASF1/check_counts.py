"""Offline diagnostics. Keep the reference metric and the equal-count check separate."""
from pathlib import Path
import sys, statistics
from report import root,read,table_file,plan,screens,modes,policies,arms,H

def collect():
    attempts=[]
    contrasts=[]
    trajectories={}
    for sid in plan['order']:
        outcome=read(Path('inputs')/sid/'labels.json')
        hits=dict(zip(outcome['genes'],outcome['hits']))
        for mode in modes:
            for policy in policies:
                for fb in arms:
                    ordered=[]
                    for k in range(1,H+1):
                        arm=fb if k>1 else 'shared'
                        directory=Path('results')/sid/mode/policy/arm/f'{k:02}'
                        if not (directory/'decision.json').exists():break
                        d=read(directory/'decision.json')
                        ordered.extend(hits[g] for g in d['selected'] if g in hits)
                        s=d['summary']
                        assert len(ordered)==s['measured'] and sum(ordered)==s['hits']
                        if k>1 or fb=='real':
                            att=d['attempts']
                            attempts.append(dict(screen=sid,sampler=mode,model=policy,arm=arm,round=k,
                                first_stop=att[0]['stop'],loop=bool(att[0]['period']),
                                retry=len(att)-1,rescued=int(len(att)==2 and d['measured']>0),
                                last_stop=att[-1]['stop'],final_loop=bool(att[-1]['period']),
                                raw_tokens=att[0]['tokens'],all_tokens=sum(a['tokens'] for a in att),
                                used=d['measured'],usable=int(d['measured']>0),hits=d['new_hits'],
                                unfilled=100-len(d['selected']),outside=len(d['selected'])-d['measured']))
                        if k==H:trajectories[(sid,mode,policy,fb)]=ordered
        names=[(sid,m,p,f) for m in modes for p in policies for f in arms]
        if all(k in trajectories for k in names):
            n=min(len(trajectories[k]) for k in names)
            for mode in modes:
                row=dict(screen=sid,sampler=mode,first_n=n)
                for p in policies:
                    for f in arms:row[p+'_'+f]=sum(trajectories[sid,mode,p,f][:n])
                    row[p+'_gain']=row[p+'_real']-row[p+'_hidden']
                row['difference']=row['rl300_gain']-row['base_gain']
                contrasts.append(row)
    usage=[]
    for mode in modes:
        for p in (*policies,'both'):
            a=[r for r in attempts if r['sampler']==mode and p in (r['model'],'both')]
            if not a:continue
            row=dict(sampler=mode,policy=p,n=len(a),complete_batches=sum(r['used']==100 for r in a),
                     first_usable=sum(r['usable'] and r['retry']==0 for r in a),first_capped=sum(r['first_stop']=='length' for r in a),
                     final_capped=sum(r['last_stop']=='length' for r in a),median_tokens=statistics.median(r['raw_tokens'] for r in a))
            for key in ['usable','retry','rescued','final_loop','all_tokens','used','unfilled','outside']:
                row[key]=sum(r[key] for r in a)
            assert row['first_usable']+row['rescued']==row['usable']
            assert row['unfilled']+row['outside']+row['used']==100*row['n']
            usage.append(row)
    if '--final' in sys.argv:
        assert len(contrasts)==13 and len(attempts)==494 and len(trajectories)==52
        assert all(r['n']==(494 if r['policy']=='both' else 247) for r in usage)
    table_file('reliability.csv',usage)
    table_file('rounds.csv',attempts)
    table_file('equal-counts.csv',contrasts)
    print(len(attempts),'distinct decisions,',len(trajectories),'complete trajectories,',len(contrasts),'equal-count checks')
if __name__=='__main__':collect()
