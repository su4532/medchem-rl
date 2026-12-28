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
import verify
async def test():
    ref=pilot.REFERENCE
    source=read(ref/'resume.json')
    with TemporaryDirectory(dir=ROOT) as d:
        out=Path(d)
        b,cases,plan=pilot.prepare(1,out)
        groups={}
        expected=[]
        for i,rel in enumerate(source['committed']):
            g=ref/rel
            scores=[];lanes=[]
            label=plan['group_order'][i]
            m=read(g/'metrics.json')
            row,graph=cases[label]
            assert m['target']==label
            for j in range(8):
                folder=g/f'sample-{j:02d}'
                seed=plan['group_seed0']+i*8+j
                s,l=verify.replay(b,row,graph,folder,f"lagguard450/update-{m['behavior']}",seed)
                scores.append(s)
                lanes.append([{k:r[k] for k in ['assay_index','turn','input_ids','output_ids','sampling_logps','stop_reason','ended_with_eos','sampling_params','assay_committed']} for r in l])
            values,credit,audit,cost,repeats=pilot.group_credit(dict(scores=scores,lanes=lanes))
            assert credit==read(g/'credit.json') and audit==read(g/'applied.json')
            for l,v,a in zip(lanes,values,audit,strict=True):
                for rec,w,prev in zip(l,v,a,strict=True):
                    base=prev['applied']/2
                    if isinstance(w,pilot.repeat_cost.Local):
                        assert w.base==base
                        v=w.vector(len(rec['output_ids']))
                    else:
                        assert w==base
                        v=[w]*len(rec['output_ids'])
                    if any(v):
                        expected.append((len(rec['input_ids'])-1,len(v),torch.tensor(v,dtype=torch.float32)/16384))
            groups[i]=(scores,lanes)
            print('Replayed',i,label,flush=True)
        class Checked(Fake):
            async def forward_backward(self,data,loss,clipping):
                for datum in data:
                    off,n,w=expected[len(seen)]
                    v=datum.loss_fn_inputs['advantages'].to_torch()
                    assert len(v)==off+n and (v[:off]==0).all() and torch.equal(v[off:],w)
                    seen.append(w)
                return await super().forward_backward(data,loss,clipping)
        b.limit=lambda x:x
        starts=[];ends=[];restores=[];saved=[];seen=[]
        async def connect(backend,state,out):
            restores.append(state['checkpoint'])
            backend.training=Checked(False)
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
            ck='tinker://'+b.training.model_id+'/weights/'+name
            b.register_owned(ck,'state')
            saved.append(ck)
            return ck
        b.batch=batch
        b.save_state=save_state
        try:await pilot.run(b,cases,plan,out,NS(counts={}),True)
        except TimeoutError:pass
        else:raise AssertionError('Missing simulated fault')
        assert read(out/'resume.json')['index']==1 and b.training.steps==1 and len(saved)==1
        report=await pilot.run(b,cases,plan,out,NS(counts={}),True)
        assert restores==[plan['origin'],saved[0]] and b.training.steps==3 and len(saved)==4
        assert report['steps']==4 and report['lagged_steps']==2 and report['peak_requests']==32
        assert [g['lag'] for g in report['groups']]==[0,0,0,0,1,1,1,1]
        assert [x['index'] for x in report['groups']]==list(range(8)) and ends[0]==1
        assert len(expected)==len(seen)
        failed=[]
        for i in [0,1]:
            s,l=groups[i]
            version=pilot.tag(450)
            failed.append(dict(scores=[dict(x,behavior_version=version) for x in s],
                lanes=[[dict(x,behavior_version=version) for x in lane] for lane in l],
                env=s[0]['environment_id'],seeds=[x['seed'] for x in s],metrics={},folder=out/f'invalid-{i}'))
        b.training=Fake(True)
        for current in [450,451,452]:
            try:await pilot.update(b,failed,current,450,out/f'fail-{current}')
            except pilot.native.PolicyVersionMismatch:assert current==452
            except pilot.native.LikelihoodMismatch:assert current<=451
            else:raise AssertionError('Guard not enforced')
        failed[1]['lanes'][0][0]['behavior_version']='wrong'
        try:pilot.validate(451,450,failed)
        except pilot.native.PolicyVersionMismatch:pass
        else:raise AssertionError('Accepted mixed provenance')
        from test_drift import diag,record
        subset=diag(record([0.]*990),record([-.3]*10))
        pilot.guard(1,subset,b.bounds)
        try:pilot.diagnostics(subset,[1,1],1,b.bounds)
        except pilot.native.LikelihoodMismatch:pass
        else:raise AssertionError('Invalid group hidden by average')
        assert b.training.steps==0
        result=dict(passed=True,sources={f:digest(ROOT/f) for f in pilot.FILES},reference=plan['reference'],
            replayed_rollouts=64,synthetic_steps=4,restarted_at=451,wrong_version_rejected=True,
            active_records_and_masks=len(seen),invalid_lag_rejected=True,per_group_guard=True,
            bad_likelihood_steps=b.training.steps,peak=report['peak_requests'],lagged=report['lagged_steps'])
        save(ROOT/'simulation.json',result)
        print(json.dumps(result))
if __name__=='__main__':asyncio.run(test())
