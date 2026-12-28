import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tinker_ppo as native
import torch


class Tensor:
    def __init__(self,value):self.value=torch.tensor(value,dtype=torch.float32)
    def to_torch(self):return self.value


class NativePPOTests(unittest.TestCase):
    def record(self):return dict(input_ids=[11,12,13],output_ids=[14,15],sampling_logps=[-1.,-2.],behavior_version='checkpoint')

    def test_prompt_mask_and_fixed_divisor_preserve_ids(self):
        r=self.record();d=native.make_datum(r,-.25,16384)
        self.assertEqual(d.model_input.to_ints(),[11,12,13,14])
        self.assertEqual(d.loss_fn_inputs['target_tokens'].to_torch().tolist(),[12,13,14,15])
        self.assertEqual(d.loss_fn_inputs['advantages'].to_torch().tolist(),[0.,0.,-.25/16384,-.25/16384])
        self.assertNotIn('weights',d.loss_fn_inputs)

    def test_loss_and_logprob_gradient_matrix_matches_callback(self):
        for dtype,tolerance in [(torch.float32,1e-7),(torch.float64,1e-12)]:
            for advantage in [-1.,-.25,0.,.25,1.]:
                with self.subTest(dtype=dtype,advantage=advantage):
                    ratios=torch.tensor([.5,.79,.8,.81,1.,1.19,1.2,1.21,2.],dtype=dtype)
                    old=torch.full_like(ratios,-3.)
                    a=(old+ratios.log()).detach().requires_grad_();b=a.detach().clone().requires_grad_()
                    x=(a-old).exp();legacy=-torch.minimum(x*advantage,x.clamp(.8,1.2)*advantage).sum()/16384
                    y=(b-old).exp();built_in=-torch.minimum(y*(advantage/16384),y.clamp(.8,1.2)*(advantage/16384)).sum()
                    legacy.backward();built_in.backward()
                    self.assertTrue(torch.allclose(legacy,built_in,atol=tolerance,rtol=tolerance))
                    self.assertTrue(torch.allclose(a.grad,b.grad,atol=tolerance,rtol=tolerance))

    def test_guard_ignores_prompt_for_policy_diagnostics(self):
        r=self.record();result=SimpleNamespace(loss_fn_outputs=[{'logprobs':Tensor([-20.,-30.,-1.,-2.])}])
        audit=native.audit_result([(r,1.)],result)[0]
        self.assertEqual(audit['mean'],0);self.assertEqual(audit['completion_clipped_fraction'],0.)

    def test_guard_failure_drains_pipeline_restores_and_never_steps(self):
        r=self.record();events=[]
        class Client:
            def forward_backward(self,data,*args):
                index=sum(x.startswith('submit') for x in events);events.append('submit'+str(index))
                async def response():
                    await asyncio.sleep(0);events.append('done'+str(index))
                    return SimpleNamespace(loss_fn_outputs=[{'logprobs':Tensor([-2.,-2.,-4. if index==0 else -1.,-2.])}],metrics={'loss:sum':0.})
                return response()
            def optim_step(self,*args):events.append('FORBIDDEN');raise AssertionError('Optimizer must not be called')
        async def restore(checkpoint):events.append('restore:'+checkpoint)
        async def exercise():
            with self.assertRaises(native.LikelihoodMismatch) as caught:
                await native.guarded_update(Client(),[[(r,1.)]]*4,dict(loss_divisor=16384),'checkpoint',restore,pipeline_depth=3)
            self.assertTrue(caught.exception.restored)
        asyncio.run(exercise())
        self.assertEqual(events[:3],['submit0','submit1','submit2'])
        self.assertIn('done2',events);self.assertEqual(events[-1],'restore:checkpoint');self.assertNotIn('submit3',events)

    def test_pipeline_preserves_chunk_submission_order_and_checks_before_step(self):
        r=self.record();events=[]
        class Client:
            def forward_backward(self,data,*args):
                i=sum(x.startswith('submit') for x in events);events.append('submit'+str(i))
                async def response():
                    await asyncio.sleep(0);events.append('done'+str(i))
                    return SimpleNamespace(loss_fn_outputs=[{'logprobs':Tensor([-2.,-2.,-1.,-2.])}],metrics={'loss:sum':1.})
                return response()
            def optim_step(self,*args):
                self_done=sum(x.startswith('done') for x in events);assert self_done==4;events.append('optim')
                async def response():return SimpleNamespace(metrics={'unclipped_grad_l2:mean':1.})
                return response()
        async def restore(checkpoint):raise AssertionError('Valid update should not restore')
        c=dict(loss_divisor=16384,learning_rate=3e-5,adam_beta1=.9,adam_beta2=.999,adam_eps=1e-8,weight_decay=0.,grad_clip_norm=1.)
        summary,_=asyncio.run(native.guarded_update(Client(),[[(r,1.)]]*4,c,'checkpoint',restore,pipeline_depth=2))
        self.assertEqual([x for x in events if x.startswith('submit')],['submit0','submit1','submit2','submit3'])
        self.assertEqual(events[-1],'optim');self.assertEqual(summary['loss_sum'],4.)

    def test_stale_group_rejected_even_when_likelihood_difference_could_be_small(self):
        r=self.record();r['behavior_version']='previous-checkpoint'
        class Client:
            def forward_backward(self,*args):raise AssertionError('Stale data must be refused before GPU work')
        async def restore(checkpoint):raise AssertionError('No gradients were computed')
        with self.assertRaises(native.PolicyVersionMismatch):
            asyncio.run(native.guarded_update(Client(),[[(r,1.)]],dict(loss_divisor=16384),'checkpoint',restore))


if __name__=='__main__':unittest.main()
