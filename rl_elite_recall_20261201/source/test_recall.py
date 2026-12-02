"""Offline reward, action, isolation, and report checks; no provider imports."""
import ast
import copy
import math
from pathlib import Path
import statistics
import unittest

from common import load_panel, observation, recall_score
from environment import Episode, InvalidAction


def fixture(start='a'):
    values = [('a', 5., '='), ('b', 9., '='),
              ('c', 9.-math.log10(3), '='), ('d', 12., '<')]
    data = dict(nodes=[dict(id=n, smiles='C'*(i+1),
                           measurement=dict(p_activity=v, relation=relation))
                       for i, (n, v, relation) in enumerate(values)],
                edges=[dict(source='a', target=n) for n in ['b', 'c', 'd']])
    return dict(start_id=start, id_key='test', total_budget=4, public_context={}), data


def assay(ep, node):
    ep.step(dict(action='branch', branch_compound_id=ep.to_id[ep.measured[0]],
                 exact_jumps=1, rationale='Explore candidate.'))
    ep.step(dict(action='assay', compound_id=ep.to_id[node], rationale='Test candidate.'))


class RecallTests(unittest.TestCase):
    def test_second_elite_adds_reward_and_first_does_not_end(self):
        ep = Episode(*fixture())
        self.assertEqual(recall_score(ep)['training_reward'], 0)
        assay(ep, 'b')
        self.assertIsNone(ep.terminal)
        first = recall_score(ep)
        self.assertEqual(first['elite_count'], 2)
        self.assertEqual(first['training_reward'], .5)
        self.assertEqual(first['elite_recall_percent'], 50)
        assay(ep, 'c')
        final = recall_score(ep)
        self.assertEqual(final['training_reward'], 1)
        self.assertEqual(final['elite_recall_percent'], 100)
        self.assertEqual(first['binary_reward'], final['binary_reward'])

    def test_nonelite_potency_improvement_has_no_reward(self):
        row, data = fixture()
        data['nodes'][3]['measurement'] = dict(p_activity=8., relation='=')
        ep = Episode(row, data)
        assay(ep, 'd')
        self.assertEqual(recall_score(ep)['pactivity_gain'], 3)
        self.assertEqual(recall_score(ep)['training_reward'], 0)

    def test_supplied_elite_has_report_credit_but_no_training_credit(self):
        ep = Episode(*fixture(start='b'))
        score = recall_score(ep)
        self.assertEqual(score['starting_elite_recall_percent'], 50)
        self.assertEqual(score['elite_recall_percent'], 50)
        self.assertEqual(score['training_reward'], 0)
        ep.step(dict(action='branch', branch_compound_id=ep.to_id['b'], exact_jumps=2, rationale='Explore candidate.'))
        ep.step(dict(action='assay', compound_id=ep.to_id['c'], rationale='Test candidate.'))
        self.assertEqual(recall_score(ep)['training_reward'], .5)
        self.assertEqual(recall_score(ep)['within_episode_recall_change_pp'], 50)

    def test_censored_label_neither_sets_best_nor_counts_as_elite(self):
        ep = Episode(*fixture())
        assay(ep, 'd')
        self.assertEqual(recall_score(ep)['elite_count'], 2)
        self.assertEqual(recall_score(ep)['elite_recovered'], 0)
        self.assertEqual(recall_score(ep)['pactivity_gain'], 0)

    def test_no_stop_repeat_or_display_credit(self):
        ep = Episode(*fixture())
        with self.assertRaises(InvalidAction):
            ep.step(dict(action='stop', rationale='Stop now.'))
        ep.step(dict(action='branch', branch_compound_id=ep.to_id['a'], exact_jumps=1, rationale='Explore candidate.'))
        self.assertEqual(len(ep.observation()['available_choices']), 3)
        self.assertEqual(recall_score(ep)['training_reward'], 0)
        with self.assertRaises(InvalidAction):
            ep.step(dict(action='assay', compound_id=ep.to_id['a'], rationale='Repeat compound.'))
        ep.measured.append('a')
        with self.assertRaises(ValueError): recall_score(ep)

    def test_budget_exhaustion_and_no_candidates(self):
        row, data = fixture(); row['total_budget'] = 2
        ep = Episode(row, data); assay(ep, 'b')
        self.assertEqual(ep.terminal, 'budget_exhausted')
        row['total_budget'] = 8
        ep = Episode(row, data)
        for n in ['b', 'c', 'd']: assay(ep, n)
        self.assertEqual(ep.terminal, 'no_candidates')
        self.assertEqual(recall_score(ep)['training_reward'], 1)

    def test_public_prompt_and_hidden_label_invariance(self):
        row, data = fixture(); other = copy.deepcopy(data)
        for node in other['nodes'][1:]: node['measurement']['p_activity'] = 99.
        a = observation(Episode(row, data), [], 'elite_recall')
        b = observation(Episode(row, other), [], 'elite_recall')
        self.assertEqual(a, b)
        self.assertIn('as many distinct elite', a['task'])
        self.assertNotIn('at least one elite', a['task'])
        self.assertNotIn('bonus of 5', a['task'])
        self.assertNotIn('elite_count', a)
        self.assertIn('allowance is 4,', a['task'])
        with self.assertRaises(ValueError): observation(Episode(row, data), [], 'shaped')

    def test_invalid_exact_data_fails(self):
        row, data = fixture(); data['nodes'][1]['measurement']['p_activity'] = float('nan')
        with self.assertRaises(ValueError): recall_score(Episode(row, data))

    def test_real_pools_match_independent_inventory(self):
        rows, data = load_panel()
        expected = [2, 4, 2, 2, 4]
        self.assertEqual([recall_score(Episode(row, data[eid]))['elite_count']
                          for eid, row in rows.items()], expected)

    def test_report_uses_recall_separately_from_any_hit(self):
        # Execute only the pure summary function; importing run would load SDKs.
        tree = ast.parse(Path(__file__).with_name('run.py').read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'summarize')
        namespace = dict(statistics=statistics)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<summary>', 'exec'), namespace)
        ep = Episode(*fixture()); assay(ep, 'b'); a = recall_score(ep)
        assay(ep, 'c'); b = recall_score(ep)
        result = namespace['summarize']([a, b])
        self.assertEqual(result['mean_elite_recall_percent'], 75)
        self.assertEqual(result['any_elite_hit_rate'], 1)
        self.assertEqual(result['mean_training_reward'], .75)
        # Group-relative credit must distinguish one elite from two elites.
        rewards = [a['training_reward'], b['training_reward']]
        self.assertEqual([r-statistics.mean(rewards) for r in rewards], [-.25, .25])


if __name__ == '__main__': unittest.main()
