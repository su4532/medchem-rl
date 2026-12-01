import asyncio
import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import curriculum
from curriculum import should_advance,initialize
from control_continuation import retention_candidates
from common import read
from run import CONFIG,ROOT,Runner


class CurriculumContract(unittest.TestCase):
    def test_stage_gate_requires_observed_elite_recovery(self):
        self.assertFalse(should_advance(10,0,64))
        self.assertFalse(should_advance(10,15,64))
        self.assertTrue(should_advance(10,16,64))
        self.assertTrue(should_advance(7,16,64))
        self.assertFalse(should_advance(3,64,64))
        with self.assertRaises(AssertionError):should_advance(10,16,16)

    def test_no_elite_probe_cannot_initialize_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);probe=root/'probe';probe.mkdir()
            for name,value in [('status.json',{'phase':'complete'}),('audit.json',{'episodes_replayed':128,'source_hashes_unchanged':True}),
                ('analysis.json',{'evaluations':[{'new_assays':10,'elite_hits':0}]})]:
                (probe/name).write_text(json.dumps(value))
            with patch.object(curriculum,'ROOT',root),patch.object(curriculum,'PROBE',probe):self.assertFalse(initialize())
            self.assertFalse((root/'progress.json').exists())

    def test_retention_preserves_evaluated_and_parent_checkpoints(self):
        base=CONFIG['parent_updates'];values=[base+1,base+2,base+20,base+21,base+22,base+23]
        rows=[dict(path=f'tinker://new/weights/continue-group-{n}',updates=n,training_run_id='new',deleted=False) for n in values]
        progress=dict(owned_checkpoints=rows,training_run_ids=['new'],checkpoint=rows[-1]['path'],initial_checkpoint='tinker://parent/weights/bootstrap')
        self.assertEqual([x['updates'] for x in retention_candidates(progress)],[base+1,base+2,base+21])
        rows[0]['path']='tinker://parent/weights/bootstrap'
        self.assertNotIn(rows[0],retention_candidates(progress))
        rows[0]['path']='tinker://parent/weights/other'
        with self.assertRaises(RuntimeError):retention_candidates(progress)

    def test_learning_hyperparameters_preserved(self):
        old=read(Path(CONFIG['parent_run'])/'configuration.json')
        for key in ['model','environment_id','group_size','learning_rate','adam_beta1','adam_beta2','adam_eps','weight_decay',
                    'grad_clip_norm','rank','train_mlp','train_attn','train_unembed','temperature','top_p','top_k','effort',
                    'max_new_tokens','max_sequence_tokens','clip','loss_divisor','contract','history','seed']:
            self.assertEqual(CONFIG[key],old[key],key)
        self.assertEqual(CONFIG['target_updates']-CONFIG['parent_updates'],100)
        self.assertEqual(CONFIG['curriculum_new_assays'],[10,7,5,3])


class Replay(unittest.IsolatedAsyncioTestCase):
    async def test_original_tight_budget_can_replay_without_any_provider_call(self):
        class NoCalls:
            def sample(self,**kwargs):raise AssertionError('Unexpected new provider call')
        with tempfile.TemporaryDirectory() as temp:
            target=Path(temp)/'sample'
            shutil.copytree(Path(CONFIG['parent_run'])/'results/updates-020/sample-00',target)
            result,records=await Runner().episode(NoCalls(),target,CONFIG['seed']+2000000,20)
            self.assertEqual(result['measurements'],4);self.assertEqual(len(records),6)


if __name__=='__main__':unittest.main(verbosity=2)
