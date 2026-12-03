"""Full-epoch continuation and transport checks; no live service calls."""
import asyncio
from dataclasses import dataclass
from pathlib import Path
import tempfile
import time
import unittest

from train import Meter, ROOT, read
import test_training
from test_training import FakeBackend
try:
    import provider
    import torch
except ImportError:
    provider=None


class RecoveryTests(unittest.TestCase):
    setUp=test_training.TrainingTests.setUp
    tearDown=test_training.TrainingTests.tearDown
    experiment=test_training.TrainingTests.experiment
    def test_no_pilot_caps_and_no_zero_reward_early_stop(self):
        self.config.update(wall_hours=None,max_sample_calls=None,max_completion_tokens=None,zero_signal_patience=None)
        FakeBackend.zero=True
        result=asyncio.run(self.experiment().train())
        self.assertEqual(result['status'],'epoch_complete')
        self.assertEqual(result['completed_groups'],2)
        self.assertEqual(result['updates'],0)

    def test_lost_checkpoint_reply_restores_last_committed_optimizer_state(self):
        self.config['recover_pending_from_checkpoint']=True
        class InterruptedSave(FakeBackend):
            fail=True
            async def save_state(self,name):
                if name.startswith('group-') and self.fail:raise RuntimeError('Lost checkpoint reply after optimizer')
                return await super().save_state(name)
        from train import Experiment
        with self.assertRaises(RuntimeError):
            asyncio.run(Experiment(self.run,self.panel,self.config,InterruptedSave).train())
        self.assertEqual(read(self.run/'progress.json')['checkpoint'],'fake://0')
        InterruptedSave.fail=False
        result=asyncio.run(Experiment(self.run,self.panel,self.config,InterruptedSave).train())
        self.assertEqual(result['updates'],2)
        self.assertEqual(result['checkpoint'],'fake://2')
        self.assertTrue(list((self.run/'training/group-000/attempts').glob('*/recovery.json')))


@unittest.skipIf(provider is None,'SDK dependencies unavailable')
class ChunkTests(unittest.TestCase):
    def test_chunked_and_monolithic_gradients_match_with_one_optimizer_step(self):
        @dataclass
        class Receipt:
            metrics: dict
            def model_dump(self,**kwargs):return dict(metrics=self.metrics)
        results=[]
        for max_records in [32,1]:
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp);config=read(ROOT/'multicampaign.json');config['backward_max_records']=max_records
                backend=provider.Backend(config,Meter(folder/'usage.json',config))
                parameter=torch.nn.Parameter(torch.zeros(2));optimizer=torch.optim.SGD([parameter],lr=.1)
                class Training:
                    calls=0;steps=0
                    async def forward_backward_custom(self,data,callback):
                        self.calls+=1;values=[]
                        for datum in data:
                            target=datum.loss_fn_inputs['target_tokens'].to_torch().tolist()[-1]
                            index=0 if target==5 else 1
                            values.append(datum.loss_fn_inputs['logprobs'].to_torch()+parameter[index])
                        loss,metrics=callback(data,values);loss.backward();return Receipt(metrics)
                    async def optim_step(self,params):
                        self.steps+=1;self.gradient=parameter.grad.detach().clone();optimizer.step()
                        return Receipt({'unclipped_grad_l2:mean':float(self.gradient.norm())})
                backend.training=Training()
                records=[[dict(input_ids=[1,2,3],output_ids=[4,5],sampling_logps=[-1.,-1.]),
                          dict(input_ids=[1,2],output_ids=[9],sampling_logps=[-1.])],
                         [dict(input_ids=[1,2,3],output_ids=[6,7],sampling_logps=[-1.,-1.])]]
                asyncio.run(backend.update(records,[[.25,0.],[-.25]],folder))
                self.assertEqual(backend.training.steps,1)
                self.assertEqual(backend.training.calls,1 if max_records==32 else 2)
                self.assertEqual(read(folder/'forward-backward.json')['skipped_zero_advantage_records'],1)
                results.append(backend.training.gradient)
        torch.testing.assert_close(results[0],results[1],rtol=0,atol=1e-9)

    def test_retention_only_selects_owned_unprotected_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            config=read(ROOT/'multicampaign.json');backend=provider.Backend(config,Meter(Path(tmp)/'usage.json',config))
            prefix='tinker://new-session:train:0/'
            for index in range(4):
                state=prefix+f'weights/{index}'
                backend.owned.extend([dict(path=state,kind='state',model_id='new-session:train:0',deleted=False),
                    dict(path=prefix+f'sampler_weights/{index}',kind='sampler',state=state,model_id='new-session:train:0',deleted=False)])
            protected={prefix+'weights/0',prefix+'weights/3','tinker://parent:train:0/weights/initial'}
            candidates=backend.retention_candidates(protected)
            self.assertEqual({r['path'] for r in candidates},{prefix+'weights/1',prefix+'sampler_weights/1'})
            backend.owned[2]['path']='tinker://someone-else/weights/unsafe'
            with self.assertRaises(RuntimeError):backend.retention_candidates(protected)


if __name__=='__main__':unittest.main()
