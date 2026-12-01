import copy
import json
import random
import unittest
from pathlib import Path
from probe import BudgetRunner
from common import observation,shaped_score,save
from environment import Episode,InvalidAction,canonical
from run import ROOT,render


class BudgetContract(unittest.TestCase):
    def test_explicit_budget_and_original_prompt_identity(self):
        runner=BudgetRunner(10);ep=Episode(runner.row,runner.data);obs=observation(ep,[],'shaped')
        self.assertEqual((obs['total_measurements_allowed'],obs['measurements_used'],obs['measurements_remaining']),(11,1,10))
        self.assertIn('10 new assays',obs['task']);self.assertNotIn('floor(0.05*N)',obs['task'])
        old=json.loads((ROOT.parent/'rl_tinker_continue_20261128/results/updates-020/sample-00/turn-000.json').read_text())
        control=BudgetRunner(3)
        self.assertEqual(old['observation'],observation(Episode(control.row,control.data),[],'shaped'))
        self.assertEqual(old['input_ids'],render(control.renderer,old['observation'])[1].to_ints())

    def test_ten_assays_legal_actions_and_rendered_visibility(self):
        runner=BudgetRunner(10);ep=Episode(runner.row,runner.data);rng=random.Random(20261128);largest=0
        for i in range(10):
            self.assertFalse(ep.terminal)
            for stage in ['branch','selection']:
                obs=observation(ep,[],'shaped');messages,prompt,_=render(runner.renderer,obs)
                self.assertIn(canonical(obs),runner.renderer.tokenizer.decode(prompt.to_ints()))
                largest=max(largest,len(prompt.to_ints()))
                self.assertEqual(obs['measurements_remaining'],10-i)
                if stage=='branch':
                    options=[(x['compound_id'],k) for x in ep.options() for k in x['available_exact_jumps']]
                    b,k=rng.choice(options);action=dict(action='branch',branch_compound_id=b,exact_jumps=k,rationale='Test branch.')
                else:action=dict(action='assay',compound_id=rng.choice(obs['available_choices'])['compound_id'],rationale='Test assay.')
                ep.step(action)
        self.assertEqual(ep.terminal,'budget_exhausted');self.assertEqual(len(ep.measured),11)
        self.assertEqual(len(ep.history),20);self.assertEqual(len(set(ep.measured)),11)
        with self.assertRaises(InvalidAction):ep.step(action)
        save(ROOT/'budget-wire-preflight.json',dict(new_assays=10,decisions=20,max_prompt_tokens=largest,
             max_context_with_full_completion=largest+4096,prompt_visibility_verified=True))

    def test_private_outcomes_and_first_hit_do_not_change_public_contract(self):
        runner=BudgetRunner(10);ep=Episode(runner.row,runner.data);other=copy.deepcopy(runner.data)
        for node in other['nodes']:
            if node['id']!=runner.row['start_id']:node['measurement']['p_activity']=77.0
        self.assertEqual(observation(ep,[],'shaped'),observation(Episode(runner.row,other),[],'shaped'))
        options=ep.options();b=options[0]['compound_id'];k=options[0]['available_exact_jumps'][0]
        ep.step(dict(action='branch',branch_compound_id=b,exact_jumps=k,rationale='Test branch.'))
        choice=ep.observation()['available_choices'][0]['compound_id'];node=ep.to_node[choice]
        ep.nodes[node]['measurement']['p_activity']=99.0
        ep.step(dict(action='assay',compound_id=choice,rationale='Test assay.'))
        self.assertTrue(ep.score()['success']);self.assertFalse(ep.terminal)
        obs=observation(ep,[],'shaped')
        self.assertNotIn('first_hit_measurement',obs);self.assertNotIn('success',obs)
        self.assertAlmostEqual(shaped_score(ep)['training_reward'],shaped_score(ep)['pactivity_gain']+5)

    def test_invalid_budget_types(self):
        for budget in [True,0,80,3.5]:
            with self.assertRaises(ValueError):BudgetRunner(budget)


if __name__=='__main__':unittest.main(verbosity=2)
