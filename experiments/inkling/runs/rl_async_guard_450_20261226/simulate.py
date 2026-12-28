"""Exercise the async loop offline, including stale guards and a durable restart."""
import pilot, torch
from shared import *
assert Path(pilot.__file__).resolve()==ROOT/"pilot.py"
from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory
from verify_reward import OfflineOptimizer
class Fake(OfflineOptimizer):
    model_id='fake:train:1'
    async def forward_backward(self,data,loss,clipping):
        if not self.mismatch:return await super().forward_backward(data,loss,clipping)
        assert loss=='ppo' and clipping==pilot.native.CLIPPING
        self.calls+=1
        outputs=[]
        for datum in data:
            lp=datum.loss_fn_inputs['logprobs'].to_torch().clone()
            lp-=.5
            outputs.append(dict(logprobs=NS(to_torch=lambda x=lp:x)))
        return NS(loss_fn_outputs=outputs,metrics={'loss:sum':0.})
    async def save_weights_and_get_sampling_client(self,kind):
        assert kind=='snapshot'
        return self
    async def optim_step(self,params):
        r=await super().optim_step(params)
        r.model_dump=lambda **kw:dict(simulated=True)
        return r
    async def sample(self,**kwargs):await asyncio.sleep(.001)

async def test():
    source=read(PREV/'results/resume.json')
    prior=PREV/'results/sessions'/source['checkpoint'].split('/')[2].replace(':','-')
    with TemporaryDirectory(dir=ROOT) as d:
        out=Path(d)
        b,cases,plan=pilot.setup_pilot(dict(checkpoint=source['checkpoint'],selected=64,pilot_cap=16),out)
        check=read(ROOT/'calibration'/'report.json')
        folder=ROOT/'calibration'/'sessions'/check['session'].replace(':','-')
        measured=read(folder/'after_DGAT2.json')
        assert pilot.guard(1,measured,b.bounds)==check['metrics']['after_DGAT2']
        try:pilot.guard(0,measured,b.bounds)
        except pilot.native.LikelihoodMismatch:pass
        else:raise AssertionError('Expected same-version rejection on shifted data')
        for key in ('DGAT2','probe','OX2R'):
            assert pilot.guard(0,read(folder/('before_'+key+'.json')))==check['metrics']['before_'+key]
        b.limit=lambda x:x
        starts=[];ends=[];restores=[];saved=[]
        groups={}
        for i,label in enumerate(plan['group_order']):
            g=prior/f'group-{454+i:03d}'
            assert read(g/'metrics.json')['target']==label
            scores=[];traces=[]
            for j in range(8):
                lane=g/f'sample-{j:02d}'
                scores.append(read(lane/'result.json'))
                traces.append([provider.read_trace(f) for f in sorted(lane.glob('turn-*.json.gz'))])
            values,credit,audit,cost=t.training_credit(scores,traces)
            assert credit==read(g/'credit.json') and audit==read(g/'applied.json')
            groups[i]=(scores,[[{k:r[k] for k in ['assay_index','turn','input_ids','output_ids','sampling_logps','stop_reason','ended_with_eos','sampling_params','assay_committed']} for r in lane] for lane in traces])
        async def connect(backend,state,out):
            restores.append(state['checkpoint'])
            backend.training=Fake(False)
            backend.training.model_id='fake:train:'+str(len(restores))
            return backend.training.model_id
        pilot.connect=connect
        async def batch(client,path,seeds,tag,row,graph):
            i=int(path.name[-2:])
            starts.append((i,tag));s,lanes=groups[i]
            assert row['environment_id']==s[0]['environment_id']
            await asyncio.gather(*(client.sample() for _ in seeds))
            if i%2==0:await asyncio.sleep(.012)
            ends.append(i)
            if i==2 and len(restores)==1:raise TimeoutError
            return ([dict(x,seed=seed,behavior_version=tag) for x,seed in zip(s,seeds,strict=True)],
                [[dict(x,behavior_version=tag) for x in lane] for lane in lanes])
        async def save_state(name):
            ck='tinker://'+b.training.model_id+'/weights/'+name;saved.append(ck);return ck
        b.batch=batch;b.save_state=save_state
        try:await pilot.run_loop(b,cases,plan,out,NS(counts={}),True)
        except TimeoutError:pass
        else:raise AssertionError('Fault not injected')
        assert read(out/'resume.json')['index']==2
        assert b.training.steps==2 and len(saved)==1 and ends[0]==1
        report=await pilot.run_loop(b,cases,plan,out,NS(counts={}),True)
        assert restores==[source['checkpoint'],saved[0]] and b.training.steps==6 and len(saved)==4
        assert report['steps']==8 and report['lagged_steps']==6 and report['peak_requests']==16
        assert [g['lag'] for g in report['groups']]==[0,1,0,1,1,1,1,1]
        assert [x['index'] for x in report['groups']]==list(range(8))
        s,l=groups[0];tag='lagguard450/update-450'
        s=[dict(x,behavior_version=tag) for x in s]
        l=[[dict(x,behavior_version=tag) for x in lane] for lane in l]
        values=t.training_credit(s,l)[0]
        b.training=Fake(True)
        for current in [450,451,452]:
            try:await pilot.bounded_update(b,b.config,current,450,s,l,values,out/f'fail-{current}')
            except pilot.native.PolicyVersionMismatch:assert current==452
            except pilot.native.LikelihoodMismatch:assert current<=451
            else:raise AssertionError('No guard failure')
        l[3][0]['behavior_version']='wrong'
        try:pilot.validate_lag(451,450,l,s)
        except pilot.native.PolicyVersionMismatch:pass
        else:raise AssertionError('Accepted mixed provenance')
        assert b.training.steps==0
        result=dict(passed=True,calibration=digest(ROOT/'calibration/report.json'),hashes={f:digest(ROOT/f) for f in ['shared.py','simulate.py','pilot.py','calibrate.py','drift.py','verify_pilot.py','test_drift.py']},
            cross_checked_full_DGAT2=True,replayed_credit_groups=8,synthetic_steps=8,restarted_at=452,wrong_version_rejected=True,
            invalid_lag_rejected=True,bad_likelihood_steps=b.training.steps,peak=report['peak_requests'],lagged=report['lagged_steps'])
        save(ROOT/'simulation.json',result)
        print(json.dumps(result))
if __name__=='__main__':asyncio.run(test())
