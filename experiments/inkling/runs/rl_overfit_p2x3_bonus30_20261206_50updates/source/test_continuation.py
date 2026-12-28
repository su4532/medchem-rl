import asyncio
import contextlib
import io
import json
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import patch

import provider
import run
from environment import save
from schedule import stopping_decision, training_seeds

ROOT=Path(__file__).resolve().parents[1]


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.c=run.read(ROOT/'configuration.json')

    def history(self,values):
        return [dict(update=5*(i+1),seeds=self.c['selection_seeds'],per_seed_recall_percent=[v]*8,
                     mean_recall_percent=v) for i,v in enumerate(values)]

    def test_legacy_training_seeds_preserved_and_new_seeds_disjoint(self):
        for group in range(self.c['seed_switch_group']):
            self.assertEqual(training_seeds(self.c,group),[self.c['training_seed_base']+group*100+i for i in range(8)])
        all_seeds=[seed for group in range(self.c['max_groups']) for seed in training_seeds(self.c,group)]
        self.assertEqual(len(all_seeds),len(set(all_seeds)))
        self.assertFalse(set(all_seeds)&set(self.c['selection_seeds']+self.c['confirmation_seeds']))

    def test_near_ceiling_and_minimum_plateau_duration(self):
        self.assertEqual(stopping_decision(self.history([96]),self.c,54)['reason'],'near_ceiling')
        self.assertFalse(stopping_decision(self.history([60]*4),self.c,54)['stop'])
        self.assertEqual(stopping_decision(self.history([60]*5),self.c,54)['reason'],'plateau')

    def test_improving_or_noisy_scores_do_not_trigger_plateau(self):
        self.assertFalse(stopping_decision(self.history([60,64,68,72,76]),self.c,54)['stop'])
        history=self.history([60]*5)
        history[0]['per_seed_recall_percent']=[30,40,50,60,70,80,90,60]
        history[-1]['per_seed_recall_percent']=list(reversed(history[0]['per_seed_recall_percent']))
        self.assertEqual(statistics.mean(history[0]['per_seed_recall_percent']),60)
        self.assertFalse(stopping_decision(history,self.c,54)['stop'])

    def test_unpaired_stopping_scores_are_rejected(self):
        history=self.history([60]*5);history[-1]['seeds']=list(reversed(history[-1]['seeds']))
        with self.assertRaisesRegex(ValueError,'fixed paired'):stopping_decision(history,self.c,54)

    def test_prompt_reward_and_model_settings_match_parent(self):
        lineage=run.read(ROOT/'lineage.json');parent=Path(lineage['parent_run']);old=run.read(parent/'configuration.json')
        keys=['model','rank','learning_rate','group_size','effort','max_new_tokens','max_sequence_tokens',
              'temperature','top_p','top_k','clip','loss_divisor','auxiliary_progress_weight','gamma',
              'credit_assignment','advantage_normalization','selection_seeds','confirmation_seeds']
        for key in keys:self.assertEqual(self.c[key],old[key],key)
        for name in ['environment.json','row.json','sequence-provenance.json']:
            self.assertEqual((ROOT/'private'/name).read_bytes(),(parent/'private'/name).read_bytes())

    def test_async_resume_keeps_two_updates_and_does_not_retrain_them(self):
        instances=[]
        class FakeBackend:
            def __init__(self,config,meter):
                self.config=config;self.meter=meter;self.owned=[];self.current_checkpoint='ckpt-2'
                self.groups=[];self.updates=0;self.evaluations=[];self.protected=[];instances.append(self)
            async def connect(self,checkpoint):self.connected=checkpoint;return dict(test=True)
            async def sampler(self):return self.current_checkpoint
            async def sampler_at(self,checkpoint):return checkpoint
            async def batch(self,client,folder,seeds,version,row,data):
                training=folder.parent.name=='training'
                if training:self.groups.append(int(folder.name.split('-')[1]))
                else:self.evaluations.append(folder.name)
                results=[];records=[]
                for index,seed in enumerate(seeds):
                    recall=(index/24*100) if training else (50. if client=='ckpt-0' else self.config.get('test_eval_scores',{}).get(client,100.))
                    reward=recall/100+.05
                    results.append(dict(environment_id=row['environment_id'],seed=seed,
                        elite_recall_percent=recall,starting_elite_recall_percent=0.,training_reward=reward,
                        elite_training_reward=recall/100,auxiliary_reward=.05,pactivity_gain=1.,
                        elite_recovered=recall/100*24,measurements=58,termination='budget_exhausted',
                        immediate_rewards=[reward]))
                    records.append([dict(turn=0,assay_index=0)])
                return results,records
            async def update(self,episodes,advantages,folder):self.updates+=1
            async def save_state(self,name):
                self.current_checkpoint='ckpt-'+str(int(name.split('-')[1]));return self.current_checkpoint
            async def prune(self,protected,**kwargs):self.protected.append(protected)
            async def close(self,success):self.closed_successfully=success
        cases=[('near_ceiling',self.c,5),
               ('target_updates',dict(self.c,target_updates=10,eval_checkpoints=[5,10],
                                      test_eval_scores={'ckpt-5':80.,'ckpt-10':70.}),10)]
        for reason,config,updates in cases:
            with self.subTest(reason=reason),tempfile.TemporaryDirectory() as d:
                root=Path(d);save(root/'configuration.json',config);save(root/'frozen-hashes.json',{})
                for name in ['row.json','environment.json']:save(root/'private'/name,run.read(ROOT/'private'/name))
                save(root/'results/progress.json',dict(checkpoint='ckpt-2',initial_checkpoint='ckpt-0',updates=2,completed_groups=2,phase='continuation_ready'))
                with patch.object(run,'ROOT',root),patch.object(provider,'Backend',FakeBackend),contextlib.redirect_stdout(io.StringIO()):
                    asyncio.run(run.main())
                result=run.read(root/'results/report.json');fake=instances[-1]
                self.assertEqual(fake.connected,'ckpt-2')
                self.assertEqual(fake.groups,list(range(2,updates)));self.assertEqual(fake.updates,updates-2)
                self.assertEqual(result['progress']['updates'],updates)
                self.assertEqual(result['stop_reason'],reason)
                self.assertEqual(result['selected_trained_checkpoint']['checkpoint'],'ckpt-5')
                self.assertIn('ckpt-5',fake.protected[-1]);self.assertIn('ckpt-'+str(updates),fake.protected[-1])
                self.assertEqual(fake.evaluations,['base-selection','update-005']+(['update-010'] if updates==10 else [])+['base-confirmation','trained-confirmation'])
                self.assertTrue(fake.closed_successfully)


if __name__=='__main__':unittest.main()
