"""Exercise the restore, credit adjustment, PPO and save path with a simulated backend."""
from tempfile import TemporaryDirectory
import asyncio
from pathlib import Path
import continue_training as t
from verify_reward import OfflineOptimizer
class StopFixture(Exception):pass
class Simulated(OfflineOptimizer):
    model_id='simulated:train:0'
    async def save_weights_and_get_sampling_client(self):return None
    async def optim_step(self,params):
        r=await super().optim_step(params)
        r.model_dump=lambda **kw:dict(simulated=True)
        return r

async def check():
    with TemporaryDirectory(dir=t.ROOT) as tmp:
        t.ROOT=Path(tmp)
        t.OUT=t.ROOT/'results'
        start=dict(t.read(t.OLD/'resume.json'),checkpoint='tinker://offline/weights/length350-update-365',groups=376,updates=365)
        t.origin=lambda:start
        prepare=t.prepare
        source=t.OLD/'sessions'/t.read(t.OLD/'resume.json')['checkpoint'].split('/')[2].replace(':','-')
        restores=[]
        order=[]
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
                if sim.steps==5:raise StopFixture
                idx=int(folder.name.split('-')[1])
                assert idx==377+len(order)
                assert seeds[0]==panel['seed_domains']['training']+8*(idx-1)
                old=source/f'group-{idx-24:03d}'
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
                assert name=='length365-update-370'
                return 'tinker://'+sim.model_id+'/weights/'+name
            b.connect,b.prune,b.close,b.batch,b.save_state=connect,prune,close,batch,save_state
            return b,cases,panel
        t.prepare=fixture
        t.ready=lambda:None
        for _ in range(2):
            try:await t.experiment()
            except StopFixture:pass
            else:raise AssertionError('Expected end of fixture data')
        state=t.read(t.OUT/'resume.json')
        assert state['updates']==370 and state['groups']==order[-1]
        assert restores==[start['checkpoint'],state['checkpoint']]
        assert state['milestones']==start['milestones']
        assert len(list(t.OUT.glob('sessions/*/*/applied.json')))==len(order)
        print('Offline continuation and optimizer-save rehearsal passed',order,flush=True)
if __name__=='__main__':asyncio.run(check())
