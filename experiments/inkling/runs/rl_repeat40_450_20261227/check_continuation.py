"""Offline tests only. Neither a sampling nor a training client is opened."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import continue500 as c, pilot, gate, verify
from shared import *

async def check():
    import verify_stage
    assert verify_stage.pilot is pilot and verify_stage.verify is verify
    t.ready()
    ref=read(pilot.REFERENCE/'report.json')
    base=gate.summary([ref])
    assert abs(base['assays_h']-ref['assays_per_hour'])<1e-8
    trial=dict(base,rollouts=128,peak=32,assays_h=base['assays_h']*1.1)
    assert gate.decide(base,trial)['accepted']
    for change in (dict(assays_h=base['assays_h']),dict(cutoff_pct=base['cutoff_pct']+5.01),
                   dict(training_recall_pct=base['training_recall_pct']-5.01),dict(max_lag=2),dict(peak=16)):
        assert not gate.decide(base,dict(trial,**change))['accepted']
    print('Tested speed, truncation, recall, lag and concurrency checks')
    with TemporaryDirectory(dir=ROOT) as td:
        tmp=Path(td)
        b,cases,panel,selection,previous,seeds=c.eval_setup(tmp/'eval')
        for name in ('base','update-450'):
            assert c.aggregate(previous['evaluations'][name],selection['heldout_targets'])==previous['heldout_summary'][name]
        assert sum(len(v) for v in seeds.values())==64
        for label in selection['heldout_targets']:
            row,graph=cases[label]
            prev=previous['evaluations']['update-450']
            d=PREV/'results/evaluation/update-450'/label/'sample-00'
            s,_=verify.replay(b,row,graph,d,prev['policy'],seeds[label][0])
            assert s==prev['targets'][label]['episodes'][0]
        print('Validated all 64 held-out seed assignments and replayed one per target from 450')
        outcome=dict(accepted=True,checks={'test':True},origin='mock-origin',start_update=458)
        b0,cases0,p1=pilot.prepare(1,tmp/'stage1')
        prior=dict(p1,group_seed0=873460064)
        c.read=lambda p:prior if p==ROOT/'stage2/plan.json' else read(p)
        out=tmp/'loop'
        b,cases,plan=c.make_plan(outcome,out)
        assert plan['group_seed0']==873460128 and plan['config']['target_updates']==500
        class Fake:
            model_id='sim'
            async def save_weights_and_get_sampling_client(self,kind):
                assert kind=='snapshot'
                return self
            async def sample(self):await asyncio.sleep(.001)
        calls=[]
        async def start(backend,state,folder):
            backend.training=Fake()
            return 'sim'
        async def save_state(name):
            return 'tinker://sim/weights/'+name
        async def batch(client,folder,seeds,version,row,graph):
            calls.extend(seeds)
            await asyncio.gather(*(client.sample() for s in seeds))
            scores=[dict(seed=s,environment_id=row['environment_id'],total_budget=row['total_budget'],
                behavior_version=version,elite_recall_percent=0,new_elites=0,termination='budget_exhausted',
                new_assays=row['total_budget']-1) for s in seeds]
            return scores,[[dict(behavior_version=version,assay_committed=True,output_ids=[1])] for s in seeds]
        async def update(b,batch,current,behavior,path):
            pilot.validate(current,behavior,batch)
            for item in batch:item['metrics'].update(total_tokens=8,cutoffs=0)
            return dict(signal=True,gradient_norm=.5)
        pilot.connect=start
        pilot.update=update
        pilot.event=lambda *args,**kwargs: None
        b.limit=lambda x:x
        b.batch=batch
        b.save_state=save_state
        result=await pilot.run(b,cases,plan,out,NS(counts={}),True)
        assert result['updates']==500 and result['steps']==42 and result['max_lag']==1
        assert result['rollouts']==672 and sorted(calls)==list(range(873460128,873460800))
        assert result['peak_requests']==32
        print('Simulated 42 updates to 500 without submitting extra rollout groups')
    save(ROOT/'continuation-tests.json',dict(passed=True,hashes=c.hashes()))

if __name__=='__main__':asyncio.run(check())
