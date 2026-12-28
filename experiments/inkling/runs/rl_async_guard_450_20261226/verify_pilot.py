"""Independently replay each committed training step. No calls to Tinker."""
import pilot
from shared import *
import math
out=ROOT/'pilot'
def verify():
    plan=read(out/'plan.json')
    assert plan['source']==digest(ROOT/'pilot.py') and plan['shared']==digest(ROOT/'shared.py')
    assert plan['native']==digest(pilot.native.__file__)
    b,cases,check=pilot.setup_pilot(read(pilot.OLD/'sweep/verified.json'))
    assert plan==check
    state=read(out/'resume.json')
    current=450;groups=[]
    for i,rel in enumerate(state['committed']):
        path=out/rel
        m=read(path/'metrics.json');start=read(path/'start.json')
        label=plan['group_order'][i];row,graph=cases[label]
        assert label==m['target']==start['target'] and m['learner_before']==current
        assert m['behavior']==current-m['lag'] and m['lag'] in (0,1)
        assert start['behavior_version']==f"lagguard450/update-{m['behavior']}"
        assert start['session']==m['session']
        scores=[];lanes=[]
        for j in range(8):
            folder=path/f'sample-{j:02d}'
            s=read(folder/'result.json')
            assert s['seed']==pilot.SEED+8*i+j==start['seeds'][j]
            assert s['behavior_version']==start['behavior_version'] and s['environment_id']==row['environment_id']
            ep=parent.Episode(row,graph);fb=[];rejected=0;lane=[]
            for k in range(s['turns']):
                rec=provider.read_trace(folder/f'turn-{k:03d}.json.gz')
                assert rec['behavior_version']==s['behavior_version'] and rec['seed']==s['seed']
                assert rec['observation']==provider.observation(ep,fb,b.config['contract'])
                assert rec['sampling_params']['seed']==provider.seed_for(s['seed'],k)%(2**31-1)
                raw=provider.read_trace(folder/f'raw-{k:03d}.json.gz')['sequences'][0]
                assert rec['output_ids']==raw['tokens'] and rec['sampling_logps']==raw['logprobs']
                fb,rejected=provider.advance(ep,rec,fb,rejected)
                lane.append(rec)
            assert ep.terminal==s['termination']
            for k,v in ep.score().items():assert v==s[k],k
            pilot.evidence(folder,lane,s['behavior_version'],s['seed'])
            scores.append(s);lanes.append(lane)
        pilot.validate_lag(current,m['behavior'],lanes,scores)
        vals,credit,audit,lens=t.training_credit(scores,lanes)
        assert read(path/'credit.json')==credit and read(path/'applied.json')==audit
        assert all(m[k]==v for k,v in lens.items())
        active=[len(u['output_ids']) for lane,vs in zip(lanes,vals) for u,v in zip(lane,vs) if v!=0]
        assert bool(active)==m['signal']
        if active:
            diag=read(path/'native-ppo.json')
            assert diag['pipeline_depth']==4 and [x['tokens'] for x in diag['audits']]==active
            stats=pilot.guard(m['lag'],diag,plan['bounds'])
            assert all(v==m[k] for k,v in stats.items())
            norm=read(path/'optimizer.json')['metrics']['unclipped_grad_l2:mean']
            assert math.isfinite(norm) and norm==m['gradient_norm'] and norm>0
            current+=1
        assert current==m['updates']
        groups.append(m)
    assert current==state['updates'] and len(groups)==state['index']
    if state['index']==pilot.N:
        report=read(out/'report.json')
        assert report['checkpoint']==state['checkpoint'] and report['groups']==groups
        assert report['lagged_steps']>0 and report['peak_requests']<=plan['max_active_requests']
        assert report['rollouts']==8*pilot.N and report['steps']==current-450
    record=dict(steps=current-450,groups=state['index'],rollouts=8*len(groups),lagged=sum(m['lag'] for m in groups),
        origin=plan['origin']['checkpoint'],checkpoint=state['checkpoint'],hashes={f:digest(out/f) for f in ('plan.json','resume.json','report.json') if (out/f).is_file()})
    save(out/'verified.json',record);print('Replayed',json.dumps(record))
if __name__=='__main__':verify()
