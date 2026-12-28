import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tinker_ppo as ppo
import torch


class Tensor:
    def __init__(self,value):self.value=torch.tensor(value,dtype=torch.float32)
    def to_torch(self):return self.value


async def _post_step_result(values):
    return SimpleNamespace(loss_fn_outputs=[{"logprobs": Tensor(values)}])


class GuardedPPOTests(unittest.TestCase):
    def record(self):return dict(input_ids=[11,12,13],output_ids=[14,15],sampling_logps=[-1.,-2.],behavior_version='checkpoint')

    def test_prompt_mask_and_fixed_divisor_preserve_ids(self):
        r=self.record();d=ppo.make_datum(r,-.25,16384)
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
                    callback = ppo._clipped_completion_loss(b, old, torch.full_like(b, advantage), 16384)
                    legacy.backward();callback.backward()
                    self.assertTrue(torch.allclose(legacy, callback, atol=tolerance, rtol=tolerance))
                    self.assertTrue(torch.allclose(a.grad,b.grad,atol=tolerance,rtol=tolerance))

    def test_guard_ignores_prompt_for_policy_diagnostics(self):
        r=self.record();result=SimpleNamespace(loss_fn_outputs=[{'logprobs':Tensor([-20.,-30.,-1.,-2.])}])
        audit=ppo.audit_result([(r,1.)],result)[0]
        self.assertEqual(audit['mean'],0);self.assertEqual(audit['completion_clipped_fraction'],0.)

    def test_guard_failure_restores_after_partial_backward_and_never_steps(self):
        record = self.record()
        events = []

        class Client:
            def forward_backward_custom(self, data, loss):
                index = len([event for event in events if event.startswith("forward")])

                async def run():
                    events.append(f"forward{index}")
                    values = torch.tensor(
                        [-2., -2., -4. if index == 1 else -1., -2.], requires_grad=True,
                    )
                    objective, metrics = loss(data, [values])
                    objective.backward()
                    events.append(f"backward{index}")
                    return SimpleNamespace(metrics=metrics)

                return run()

            def optim_step(self, *args):
                raise AssertionError("Optimizer must not be called")

        async def restore(checkpoint):
            events.append(f"restore:{checkpoint}")

        async def exercise():
            with self.assertRaises(ppo.LikelihoodMismatch) as caught:
                await ppo.guarded_update(
                    Client(), [[(record, 1.)]] * 3, dict(loss_divisor=16384),
                    "checkpoint", restore, pipeline_depth=3,
                )
            self.assertTrue(caught.exception.restored)

        asyncio.run(exercise())
        self.assertEqual(events, ["forward0", "backward0", "forward1", "restore:checkpoint"])

    def test_legacy_pipeline_argument_routes_only_through_serial_callback(self):
        record = self.record()
        events = []

        class Client:
            def forward_backward(self, *args):
                raise AssertionError("Native PPO must not be called")

            def forward_backward_custom(self, data, loss):
                events.append("submit")

                async def run():
                    values = torch.tensor([-2., -2., -1., -2.], requires_grad=True)
                    objective, metrics = loss(data, [values])
                    objective.backward()
                    torch.testing.assert_close(
                        values.grad, torch.tensor([0., 0., -1/16384, -1/16384]),
                    )
                    events.append("done")
                    return SimpleNamespace(metrics=metrics)

                return run()

            def optim_step(self, params):
                self_calls = events.count("done")
                if self_calls != 4:
                    raise AssertionError("Optimizer called before every backward finished")
                events.append("optim")

                async def run():
                    return SimpleNamespace(metrics={"unclipped_grad_l2:mean": 1.})

                return run()

            def forward(self, data, loss_fn):
                self_check = events.count("optim")
                if self_check != 1 or loss_fn != "cross_entropy":
                    raise AssertionError("Expected a forward-only check after the optimizer")
                if set(data[0].loss_fn_inputs) != {"target_tokens", "weights"}:
                    raise AssertionError("Forward check must only request target-token logprobs")
                events.append("score")
                return _post_step_result([-2., -2., -0.95, -1.95])

        async def restore(checkpoint):
            raise AssertionError("Valid update should not restore")

        config = dict(loss_divisor=16384, learning_rate=3e-5, adam_beta1=.9,
                      adam_beta2=.999, adam_eps=1e-8, weight_decay=0., grad_clip_norm=1.)
        summary, _ = asyncio.run(ppo.guarded_update(
            Client(), [[(record, 1.)]] * 4, config, "checkpoint", restore, pipeline_depth=4,
        ))
        self.assertEqual(events, ["submit", "done"] * 4 + ["optim"] + ["score"] * 4)
        self.assertEqual(summary["transport"], "ppo_callback")
        self.assertEqual(summary["pipeline_depth"], 1)
        self.assertEqual(summary["loss_sum"], -8 / 16384)
        self.assertGreater(summary["ppo_improvement"], 0.)

    def test_reversed_coin_update_is_rejected_and_restores_checkpoint(self):
        events = []
        original = [-0.4742358, -1.0015719]
        reversed_logprobs = [-0.834741, -0.439887]
        records = [
            (dict(input_ids=[11], output_ids=[14+i], sampling_logps=[old],
                  behavior_version="checkpoint"), advantage)
            for i, (old, advantage) in enumerate(zip(original, [1., -1.], strict=True))
        ]

        class Client:
            def forward_backward_custom(self, data, loss):
                async def run():
                    values = [torch.tensor([p], requires_grad=True) for p in original]
                    objective, metrics = loss(data, values)
                    objective.backward()
                    return SimpleNamespace(metrics=metrics)
                return run()

            def optim_step(self, params):
                events.append("optimizer")
                async def run():
                    return SimpleNamespace(metrics={"unclipped_grad_l2:mean": 0.038})
                return run()

            def forward(self, data, loss_fn):
                events.append("post-step score")
                async def run():
                    return SimpleNamespace(loss_fn_outputs=[
                        {"logprobs": Tensor([v])} for v in reversed_logprobs
                    ])
                return run()

        async def restore(checkpoint):
            events.append(f"restore:{checkpoint}")

        config = dict(loss_divisor=16384, learning_rate=3e-6, adam_beta1=.9,
                      adam_beta2=.999, adam_eps=1e-8, weight_decay=0., grad_clip_norm=1.)
        with self.assertRaises(ppo.RejectedOptimizerUpdate) as caught:
            asyncio.run(ppo.guarded_update(Client(), [records], config, "checkpoint", restore))
        self.assertTrue(caught.exception.restored)
        self.assertGreater(caught.exception.loss_after, caught.exception.loss_before)
        self.assertEqual(events, ["optimizer", "post-step score", "restore:checkpoint"])

    def test_stale_group_rejected_even_when_likelihood_difference_could_be_small(self):
        r=self.record();r['behavior_version']='previous-checkpoint'
        class Client:
            def forward_backward_custom(self,*args):raise AssertionError('Stale data must be refused before GPU work')
        async def restore(checkpoint):raise AssertionError('No gradients were computed')
        with self.assertRaises(ppo.PolicyVersionMismatch):
            asyncio.run(ppo.guarded_update(Client(),[[(r,1.)]],dict(loss_divisor=16384),'checkpoint',restore))


if __name__=='__main__':unittest.main()
