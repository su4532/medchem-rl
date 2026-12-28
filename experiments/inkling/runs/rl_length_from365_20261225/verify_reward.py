"""Offline audit of actual training batches and the native PPO interface."""
import asyncio, os, hashlib
from pathlib import Path
import continue_training as t
from types import SimpleNamespace
import torch, native

class OfflineOptimizer:
    def __init__(self,mismatch):
        self.mismatch=mismatch
        self.steps=0
        self.calls=0
    async def forward_backward(self,data,loss,clipping):
        assert loss=='ppo' and clipping==native.CLIPPING
        self.calls+=1
        outputs=[]
        for datum in data:
            lp=datum.loss_fn_inputs['logprobs']
            if self.mismatch:
                bad=lp.to_torch().clone()
                bad[-1]+=2
                lp=SimpleNamespace(to_torch=lambda bad=bad:bad)
            outputs.append(dict(logprobs=lp))
        return SimpleNamespace(loss_fn_outputs=outputs,metrics={'loss:sum':0.})
    async def optim_step(self,params):
        self.steps+=1
        return SimpleNamespace(metrics={'unclipped_grad_l2:mean':.35})

async def verify():
    t.OUT=t.ROOT/'offline'
    b,cases,panel=t.base_setup()
    sources=t.read(t.ROOT/'replay-sources.json')
    rows=[]
    tested=False
    for g in range(362,375):
        source=sources[str(g)]
        session=t.PREV/'results/sessions'/source.replace(':','-')
        old=session/f'group-{g:03d}'
        m=t.read(old/'metrics.json')
        scores=[];traces=[]
        for i in range(8):
            folder=old/f'sample-{i:02d}'
            score=t.read(folder/'result.json')
            assert score['seed']==panel['seed_domains']['training']+(g-1)*8+i
            assert score['behavior_version']==source+'/update-'+str(m['updates']-int(m['signal']))
            lane=[t.provider.read_trace(folder/f'turn-{j:03d}.json.gz') for j in range(score['turns'])]
            scores.append(score);traces.append(lane)
        adjusted,credit,audit,metrics=t.training_credit(scores,traces,b.renderer.tokenizer)
        assert credit==t.read(old/'credit.json')
        assert m['updates']==g-11
        previous=t.read(old/'applied.json')
        for prev,now in zip(previous,audit,strict=True):
            for before,after in zip(prev,now,strict=True):
                assert all(before[k]==after[k] for k in ['original','reasoning','generated','cutoff','committed','turn'])
                E=scores[0]['elite_count']
                expected=.5 if after['cutoff'] else .1*min(1,max(0,(after['reasoning']-8192)/8192))
                assert t.math.isclose(after['applied'],after['original']-expected/E,abs_tol=1e-12)
                if not after['cutoff'] and after['reasoning']<=8192:assert after['applied']==before['applied']
                if after['cutoff']:assert t.math.isclose(before['applied']-after['applied'],.4/E)
        metrics['old_mass']=m['extra_mass']
        metrics['old_charged']=m['charged']
        assert metrics['cutoffs']==m['terminations'].get('output_limit',0)
        chunks=t.parent.split_records(traces,adjusted,b.config['backward_token_budget'],b.config['backward_max_records'])
        current={id(r):v for chunk in chunks for r,v in chunk}
        negative=0;fixed=0
        for lane,saved in zip(traces,audit,strict=True):
            for r,a in zip(lane,saved,strict=True):
                assert current.get(id(r),0)==a['applied']
                if a['cutoff']:
                    assert current[id(r)]<0
                    negative+=1
                    fixed+=int(a['original']==0)
                if a['local_cost']>0:
                    vec=native.make_datum(r,a['applied'],b.config['loss_divisor']).loss_fn_inputs['advantages'].to_torch()
                    off=len(r['input_ids'])-1
                    assert torch.all(vec[:off]==0) and len(vec[off:])==len(r['output_ids'])
                    assert torch.allclose(vec[off:],torch.full_like(vec[off:],a['applied']/16384),atol=1e-12)
        assert fixed==metrics['originally_neutral_cutoffs']
        if not tested and fixed:
            for mismatch in [True,False]:
                mock=OfflineOptimizer(mismatch)
                discards=[]
                async def discard(ck):discards.append(ck)
                version=scores[0]['behavior_version']
                try:
                    await t.parent.guarded_update(mock,chunks,b.config,version,discard,pipeline_depth=4)
                except t.parent.LikelihoodMismatch:
                    assert mismatch and mock.steps==0 and discards==[version]
                else:
                    assert not mismatch and mock.steps==1 and not discards and mock.calls==len(chunks)
            tested=True
        rows.append(dict(group=g,target=m['target'],negative_cutoffs=negative,neutral_fixed=fixed,**metrics))
        print(g,m['target'],negative,fixed,flush=True)
    fields=['cutoffs','negative_cutoffs','neutral_fixed','positive_reversed','charged','long_turns','turns','original_mass','extra_mass','cost_only','old_mass','old_charged']
    summary={k:sum(r[k] for r in rows) for k in fields}
    assert tested and summary['cutoffs']==summary['negative_cutoffs']==35
    assert summary['neutral_fixed']==12 and summary['positive_reversed']==0
    assert summary['old_charged']==70 and summary['charged']==182 and summary['turns']==1968
    result=dict(groups=len(rows),source=t.digest(t.__file__),cost=t.digest(t.cost.__file__),
                reference_plan=t.digest(t.PREV/'plan.json'),replay_sources=t.digest(t.ROOT/'replay-sources.json'),
                native_guard=tested,optimizer_simulated=tested,
                test_sha256=t.digest(__file__),rows=rows,**summary)
    t.pin(t.ROOT/'verified.json',result)
    print(summary,flush=True)
if __name__=='__main__':
    os.umask(0o077)
    asyncio.run(verify())
