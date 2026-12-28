"""Replay training rollouts, credit assignment, likelihood checks and optimizer records."""
from shared import *
import pilot, math

def replay(b,row,graph,folder,version,seed):
    s=read(folder/'result.json')
    assert s['seed']==seed and s['behavior_version']==version and s['environment_id']==row['environment_id']
    ep=parent.Episode(row,graph)
    fb=[]
    rejected=0
    lane=[]
    for k in range(s['turns']):
        rec=provider.read_trace(folder/f'turn-{k:03d}.json.gz')
        assert not ep.terminal and rec['observation']==provider.observation(ep,fb,b.config['contract'])
        before=provider.canonical(rec)
        fb,rejected=provider.advance(ep,rec,fb,rejected)
        assert before==provider.canonical(rec)
        lane.append(rec)
    assert ep.terminal==s['termination'] and s['total_budget']==row['total_budget']
    for k,v in ep.score().items():
        assert v==s[k],k
    assert s['immediate_rewards']==[r['immediate_reward'] for r in lane if r['assay_committed']]
    assert s['output_tokens']==sum(len(r['output_ids']) for r in lane)
    pilot.evidence(folder,lane,version,seed)
    return s,lane

def verify_records(out,b,cases,plan):
    state=read(out/'resume.json')
    current=plan['start']
    checkpoint=plan['origin']
    report=read(out/'report.json')
    assert not list(out.rglob('reject.json'))
    assert report==pilot.summarize(out,plan,state) and 0<report['peak_requests']<=plan['max_active_requests']
    assert state['index']==len(state['committed'])==len(report['pairs'])
    assert state['index']==plan['groups']//2 or state['updates']==plan['config']['target_updates']
    assert report['rollouts']==16*state['index'] and report['max_lag']<=1
    owned=read(out/'owned-checkpoints.json')
    for k,rel in enumerate(state['committed']):
        path=out/rel
        p=read(path/'metrics.json')
        assert p['index']==k and p['learner_before']==current
        assert p['behavior']==current-p['lag'] and p['lag'] in (0,1)
        ns=[]
        lengths=[]
        for j in (0,1):
            i=k*2+j
            group=path/f'group-{i:02d}'
            m=read(group/'metrics.json')
            start=read(group/'start.json')
            label=plan['group_order'][i]
            row,graph=cases[label]
            assert m==p['groups'][j] and m['index']==i and label==m['target']==start['target']
            assert start['session']==p['session'] and all(m[z]==p[z] for z in ('session','behavior','learner_before','lag','updates'))
            version=pilot.tag(p['behavior'])
            assert start['behavior_version']==version
            scores=[]
            lanes=[]
            for a in range(8):
                seed=plan['group_seed0']+i*8+a
                assert seed==start['seeds'][a]
                s,l=replay(b,row,graph,group/f'sample-{a:02d}',version,seed)
                scores.append(s)
                lanes.append(l)
            vals,credit,audit,lens,repeats=pilot.group_credit(dict(scores=scores,lanes=lanes))
            assert read(group/'repetitions.json')==repeats
            assert read(group/'credit.json')==credit and read(group/'applied.json')==audit
            assert all(m[z]==v for z,v in {**t.score_summary(scores,lanes),**lens}.items())
            assert m['assays']==sum(s['new_assays'] for s in scores)
            active=[len(x['output_ids']) for lane,vs in zip(lanes,vals,strict=True) for x,v in zip(lane,vs,strict=True) if v!=0]
            ns.append(len(active))
            lengths.extend(active)
            assert m['signal']==bool(active)
            del lanes,scores
        assert p['signal']==bool(lengths) and p['records_per_group']==ns
        if lengths:
            details=read(path/'native-ppo.json')
            assert details['pipeline_depth']==4 and details['backward'] and p['loss']==details['loss_sum']
            assert [a['tokens'] for a in details['audits']]==lengths
            rows,full=pilot.diagnostics(details,ns,p['lag'],plan['bounds'])
            for row,m in zip(rows,p['groups'],strict=True):
                assert all(m[z]==v for z,v in row.items())
            assert all(p[z]==v for z,v in full.items())
            norm=read(path/'optimizer.json')['metrics']['unclipped_grad_l2:mean']
            assert math.isfinite(norm) and norm==p['gradient_norm'] and norm>0
            current+=1
            checkpoint=p['checkpoint']
            assert checkpoint==f"tinker://{p['session']}/weights/repeat40-s{plan['stage']}-{current}"
            assert any(x['path']==checkpoint and x['kind']=='state' and not x['deleted'] for x in owned)
        else:
            assert not (path/'optimizer.json').exists()
        assert current==p['updates'] and checkpoint==p['checkpoint']
    assert current==state['updates'] and checkpoint==state['checkpoint']
    assert report['steps']==current-plan['start']
    record=dict(steps=report['steps'],groups=len(report['groups']),rollouts=report['rollouts'],
        lagged=report['lagged_steps'],origin=plan['origin'],checkpoint=checkpoint,
        hashes={f:digest(out/f) for f in ('plan.json','resume.json','report.json')})
    pin(out/'verified.json',record)
    print('Verified',json.dumps(record),flush=True)

if __name__=='__main__':
    lock=locked()
    stage=int(sys.argv[1])
    out=ROOT/f'stage{stage}'
    b,cases,plan=pilot.prepare(stage,out)
    verify_records(out,b,cases,plan)
