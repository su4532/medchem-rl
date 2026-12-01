import copy
import random
import unittest
from pathlib import Path
from fixed_budget import FixedBudget
from common import read,observation,shaped_score,save
from environment import Episode,InvalidAction,canonical
from run import ROOT,CONFIG,render
from control_continuation import retention_candidates


class FixedBudgetContract(unittest.TestCase):
    def test_20percent_includes_start_and_exhausts_after_fifteen_new_assays(self):
        runner=FixedBudget();ep=Episode(runner.row,runner.data);rng=random.Random(20261128);largest=0
        initial=observation(ep,[],'shaped')
        self.assertEqual(len(ep.nodes),80)
        self.assertEqual((initial['total_measurements_allowed'],initial['measurements_used'],initial['measurements_remaining']),(16,1,15))
        self.assertIn('15 new assays',initial['task']);self.assertNotIn('floor(0.05*N)',initial['task'])
        for i in range(15):
            self.assertFalse(ep.terminal)
            options=[(o['compound_id'],k) for o in ep.options() for k in o['available_exact_jumps']]
            b,k=rng.choice(options)
            for action_type in ['branch','assay']:
                obs=observation(ep,[],'shaped');messages,prompt,_=render(runner.renderer,obs)
                self.assertEqual(obs['measurements_remaining'],15-i)
                self.assertIn(canonical(obs),runner.renderer.tokenizer.decode(prompt.to_ints()))
                largest=max(largest,len(prompt.to_ints()))
                if action_type=='branch':action=dict(action='branch',branch_compound_id=b,exact_jumps=k,rationale='Test branch.')
                else:action=dict(action='assay',compound_id=rng.choice(obs['available_choices'])['compound_id'],rationale='Test assay.')
                ep.step(action)
        self.assertEqual(ep.terminal,'budget_exhausted');self.assertEqual(len(ep.measured),16)
        self.assertEqual(len(set(ep.measured)),16);self.assertEqual(len(ep.history),30)
        with self.assertRaises(InvalidAction):ep.step(action)
        score=shaped_score(ep)
        self.assertAlmostEqual(score['training_reward'],score['pactivity_gain']+5*score['success'])
        save(ROOT/'budget-wire-preflight.json',dict(pool=80,total_measurements=16,new_assays=15,
             decisions=30,max_prompt_tokens=largest,max_context_with_full_completion=largest+4096,
             prompt_visibility_verified=True))

    def test_private_outcomes_and_stop_are_not_exposed(self):
        runner=FixedBudget();ep=Episode(runner.row,runner.data);other=copy.deepcopy(runner.data)
        for node in other['nodes']:
            if node['id']!=runner.row['start_id']:node['measurement']['p_activity']=100.
        self.assertEqual(observation(ep,[],'shaped'),observation(Episode(runner.row,other),[],'shaped'))
        with self.assertRaises(InvalidAction):ep.step(dict(action='stop',rationale='Stop now.'))
        self.assertEqual(len(ep.measured),1)

    def test_parent_optimizer_lineage_and_learning_settings(self):
        old=read(Path(CONFIG['parent_run'])/'configuration.json');parent=read(Path(CONFIG['parent_run'])/'progress.json')
        runner=FixedBudget()
        self.assertEqual(runner.progress['checkpoint'],parent['checkpoint'])
        self.assertEqual(runner.progress['base_updates'],200)
        self.assertEqual(CONFIG['target_updates'],300)
        for key in ['model','environment_id','group_size','learning_rate','adam_beta1','adam_beta2','adam_eps','weight_decay',
                    'grad_clip_norm','rank','train_mlp','train_attn','train_unembed','temperature','top_p','top_k','effort',
                    'max_new_tokens','max_sequence_tokens','clip','loss_divisor','contract','history','seed']:
            self.assertEqual(CONFIG[key],old[key],key)

    def test_retention_only_removes_this_run_nonmilestones(self):
        values=[201,202,220,221,222,223]
        rows=[dict(path=f'tinker://new/weights/continue-group-{n}',updates=n,training_run_id='new',deleted=False) for n in values]
        p=dict(owned_checkpoints=rows,training_run_ids=['new'],checkpoint=rows[-1]['path'],initial_checkpoint='parent100')
        self.assertEqual([x['updates'] for x in retention_candidates(p)],[201,202,221])
        rows[0]['path']='tinker://other/weights/important'
        with self.assertRaises(RuntimeError):retention_candidates(p)


if __name__=='__main__':unittest.main(verbosity=2)
