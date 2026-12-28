"""Offline checkpoint transition and terminal evaluation tests. No service client."""
import asyncio, shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import continue_training as t
from verify_reward import OfflineOptimizer

class Simulated(OfflineOptimizer):
    model_id='simulated:train:0'
    async def save_weights_and_get_sampling_client(self):return None
    async def optim_step(self,params):
        r=await super().optim_step(params)
        r.model_dump=lambda **kw:dict(simulated=True)
        return r

class EndOfFixture(Exception):pass

async def check():
    real=t.ROOT
    original=t.origin()
    with TemporaryDirectory(dir=real) as tmp:
        t.ROOT=Path(tmp)
        t.OUT=t.ROOT/'results'
        shutil.copy(real/'origin.json',t.ROOT/'origin.json')
        prepare=t.prepare
        source=t.PREV/'results/sessions'/original['checkpoint'].split('/')[2].replace(':','-')
        restores=[];order=[];evalseeds={}
        sim=Simulated(False)
        def fixture():
            b,cases,panel=prepare()
            async def connect(ck):
                restores.append(ck)
                b.training=sim
                return dict(simulated=True)
            async def prune(*args,**kwargs):pass
            async def close(*args,**kwargs):pass
            async def batch(client,folder,seeds,version,row,graph):
                if folder.parent.name=='update-450':
                    name=folder.name
                    reference=t.read(t.PREV/f'results/evaluation/update-400/{name}/summary.json')
                    original_episodes=reference['episodes']
                    assert list(seeds)==[e['seed'] for e in original_episodes]
                    evalseeds[name]=list(seeds)
                    return [dict(e,behavior_version=version) for e in original_episodes], [[dict(output_ids=[1],assay_committed=True)] for _ in seeds]
                if sim.steps==5:raise EndOfFixture
                idx=int(folder.name.split('-')[1])
                assert idx==412+len(order)
                assert version.endswith('/update-'+str(400+len(order)))
                assert seeds[0]==panel['seed_domains']['training']+8*(idx-1)
                old=source/f'group-{idx-16:03d}'
                order.append(idx)
                scores=[];lanes=[]
                for i in range(8):
                    d=old/f'sample-{i:02d}'
                    s=t.read(d/'result.json')
                    assert s['environment_id']==row['environment_id']
                    scores.append(dict(s,seed=seeds[i],behavior_version=version))
                    lanes.append([dict(t.provider.read_trace(p),seed=seeds[i],behavior_version=version) for p in sorted(d.glob('turn-*.json.gz'))])
                return scores,lanes
            async def save_state(name):
                assert name=='length400-update-405'
                return 'tinker://'+sim.model_id+'/weights/'+name
            b.connect,b.prune,b.close,b.batch,b.save_state=connect,prune,close,batch,save_state
            return b,cases,panel
        t.prepare=fixture
        t.ready=lambda:None
        for _ in range(2):
            try:await t.experiment()
            except EndOfFixture:pass
            else:raise AssertionError('Expected end of fixture data')
        state=t.read(t.OUT/'resume.json')
        assert state['updates']==405 and state['groups']==order[-1]==416
        assert restores==[original['checkpoint'],state['checkpoint']]
        assert state['milestones']==original['milestones']
        assert len(list(t.OUT.glob('sessions/*/*/applied.json')))==5
        print('Simulated restore 400, save 405 and restore 405 passed',order,flush=True)
        # A checkpoint saved before evaluation should resume evaluation only.
        state.update(updates=450,groups=461,checkpoint='tinker://simulated:train:0/weights/length400-update-450')
        state['milestones']['450']=state['checkpoint']
        t.save(t.OUT/'resume.json',state)
        await t.experiment()
        report=t.read(t.OUT/'report.json')
        assert report['heldout_vs_400']['macro_delta_pp']==0
        assert report['heldout_summary']['update-450']['cutoffs']==16
        assert report['status']=='complete' and report['updates']==450
        assert len(evalseeds)==8 and sum(map(len,evalseeds.values()))==64
        assert sim.steps==5
        print('Simulated 450 stop, 64 matched seeds and held-out reporting passed',flush=True)
if __name__=='__main__':asyncio.run(check())
