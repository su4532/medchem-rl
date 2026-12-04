"""Actual SDK/renderer and CPU-gradient smoke tests; no service or API key.

Install requirements.live.txt to run these; core lifecycle tests need no SDK.
Scripted completions are test fixtures, never evidence of model performance.
"""
import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
import unittest

try:
    import provider
    import torch
except ImportError:
    provider = None

from common import observation
from environment import Episode, canonical
from test_recall import fixture
from train import Meter, ROOT, read


@unittest.skipIf(provider is None, 'Live SDK/renderer dependencies not installed')
class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.path = Path(self.temp.name)
        self.config = read(ROOT/'multicampaign.json')
    def tearDown(self): self.temp.cleanup()

    def test_real_renderer_sample_parse_action_and_cached_replay(self):
        config = self.config; meter = Meter(self.path/'usage.json', config)
        backend = provider.Backend(config, meter)
        @dataclass
        class Sequence:
            tokens: list
            logprobs: list
            stop_reason: str = 'stop'
        @dataclass
        class Response:
            sequences: list
        class ScriptedClient:
            calls = 0
            async def sample(self, **kwargs):
                self.calls += 1
                renderer = backend.renderer
                prompt = kwargs['prompt'].to_ints()
                decoded = renderer.tokenizer.decode(prompt)
                obs, _ = json.JSONDecoder().raw_decode(decoded[decoded.index('{'):])
                if obs['stage'] == 'branch':
                    choice = obs['branch_options'][0]
                    action = dict(action='branch', branch_compound_id=choice['compound_id'],
                                  exact_jumps=choice['available_exact_jumps'][0], rationale='Scripted branch.')
                else:
                    action = dict(action='assay', compound_id=obs['available_choices'][0]['compound_id'], rationale='Scripted measurement.')
                messages = [dict(role='system', content=provider.SYSTEM), dict(role='user', content=canonical(obs)),
                            dict(role='assistant', content=canonical(action))]
                example = renderer.render_for_sft(provider.chat.MessageList.from_openai_chat_dicts(messages))[0]
                full = provider.token_spans_to_tinker_model_input(example.input_token_spans).to_ints()
                self_outer.assertEqual(full[:len(prompt)], prompt)
                tokens = full[len(prompt):]
                return Response([Sequence(tokens, [-1.] * len(tokens))])
        self_outer = self; raw = ScriptedClient(); client = backend.limit(raw)
        row, data = fixture(); row.update(environment_id='fixture', target='fixture')
        async def run():
            first = await backend.batch(client, self.path/'episodes', [1, 2], 'fixture-policy', row, data)
            calls = raw.calls
            replay = await backend.batch(client, self.path/'episodes', [1, 2], 'fixture-policy', row, data)
            self.assertEqual(raw.calls, calls)
            self.assertEqual(first, replay)
            return first
        results, records = asyncio.run(run())
        self.assertTrue(all(r['measurements'] == 4 for r in results))
        self.assertTrue(all(r['termination'] == 'budget_exhausted' for r in results))
        self.assertEqual(meter.state['sample_calls'], 12)
        self.assertTrue(all(len(episode) == 6 for episode in records))
        # Validation campaigns run concurrently with independent episode state.
        other=dict(row,environment_id='other',target='other',start_id='b',total_budget=2)
        async def concurrent():
            return await asyncio.gather(
                backend.batch(client,self.path/'parallel-a',[3],'fixture-policy',row,data),
                backend.batch(client,self.path/'parallel-b',[4],'fixture-policy',other,data))
        parallel=asyncio.run(concurrent())
        self.assertEqual(parallel[0][0][0]['environment_id'],'fixture')
        self.assertEqual(parallel[0][0][0]['measurements'],4)
        self.assertEqual(parallel[1][0][0]['environment_id'],'other')
        self.assertEqual(parallel[1][0][0]['measurements'],2)
        self.assertEqual(meter.state['sample_calls'],20)

    def test_actual_datum_masks_and_cpu_optimizer_update(self):
        backend = provider.Backend(self.config, Meter(self.path/'usage.json', self.config))
        records = [[dict(input_ids=[1,2,3], output_ids=[4,5], sampling_logps=[-1.,-1.])],
                   [dict(input_ids=[1,2,3], output_ids=[6,7], sampling_logps=[-1.,-1.])]]
        parameter = torch.nn.Parameter(torch.zeros(2))
        optimizer = torch.optim.Adam([parameter], lr=1e-3)
        @dataclass
        class Receipt:
            metrics: dict
            def model_dump(self, **kwargs): return dict(metrics=self.metrics)
        class LocalTraining:
            async def forward_backward_custom(self, data, callback):
                values = []
                for i, datum in enumerate(data):
                    mask = datum.loss_fn_inputs['weights'].to_torch()
                    self_outer.assertEqual(mask.tolist(), [0.,0.,1.,1.])
                    old = datum.loss_fn_inputs['logprobs'].to_torch()
                    values.append(old + parameter[i])
                loss, metrics = callback(data, values); loss.backward()
                return Receipt(metrics)
            async def optim_step(self, params):
                grad = float(parameter.grad.norm()); optimizer.step()
                return Receipt({'unclipped_grad_l2:mean': grad})
        self_outer = self; backend.training = LocalTraining()
        asyncio.run(backend.update(records, [[.25], [-.25]], self.path))
        self.assertGreater(float(parameter[0].detach()), 0)
        self.assertLess(float(parameter[1].detach()), 0)
        self.assertTrue(read(self.path/'likelihood-audit.json')['pass_guard'])

    def test_likelihood_mismatch_stops_before_backward(self):
        datum = provider.make_datum(dict(input_ids=[1,2], output_ids=[3], sampling_logps=[-1.]), 1.)
        callback = provider.loss_callback(self.path/'guard.json', self.config)
        values = torch.tensor([0., 2.], requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, 'likelihood mismatch'): callback([datum], [values])
        self.assertIsNone(values.grad)
        self.assertFalse(read(self.path/'guard.json')['pass_guard'])

    def test_sampler_snapshots_reuse_current_trainer_and_support_old_policies(self):
        backend = provider.Backend(self.config, Meter(self.path/'usage.json', self.config))
        backend.current_checkpoint = 'state-0'
        class Training:
            model_id = 'fixture:train:0'
            saves = 0
            async def save_weights_for_sampler(self, name):
                self.saves += 1
                return type('Snapshot', (), dict(path='tinker://fixture:train:0/sampler_weights/'+name))()
        class Service:
            calls = []
            async def create_sampling_client(self, model_path):
                self.calls.append(model_path)
                return object()
        backend.training = Training(); backend.service = Service()
        async def check():
            await backend.sampler()
            backend.current_checkpoint = 'state-1'
            await backend.sampler()
            await backend.sampler_at('state-0')
            self.assertEqual(backend.training.saves, 2)
            self.assertEqual(backend.service.calls[0], backend.service.calls[2])
            with self.assertRaises(RuntimeError): await backend.sampler_at('unknown-state')
        asyncio.run(check())


if __name__ == '__main__': unittest.main()
