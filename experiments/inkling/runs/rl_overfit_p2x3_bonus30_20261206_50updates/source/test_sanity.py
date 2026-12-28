import copy
import json
import math
from pathlib import Path
import unittest

from common import observation, read
from credit import turn_advantages
from environment import Episode, canonical
from provider import advance, render
from schedule import training_seeds

ROOT = Path(__file__).resolve().parents[1]


class SanityTests(unittest.TestCase):
    def setUp(self):
        self.row = read(ROOT/'private/row.json')
        self.data = read(ROOT/'private/environment.json')

    def execute(self, ep, target):
        branch, jumps = next((o['compound_id'], k) for o in ep.options() for k in o['available_exact_jumps']
                             if target in ep.shell(ep.to_node[o['compound_id']], k))
        for action in [dict(action='branch', branch_compound_id=branch, exact_jumps=jumps, rationale='Choose a legal branch.'),
                       dict(action='assay', compound_id=ep.to_id[target], rationale='Measure this compound.')]:
            record = dict(ended_with_eos=True, text=canonical(action))
            advance(ep, record, [], 0, .05)
        return record

    def test_all_elites_can_be_measured_within_allowance(self):
        exact = {n['id']: n['measurement']['p_activity'] for n in self.data['nodes'] if n['measurement'].get('relation','=') == '='}
        elites = [n for n, v in exact.items() if v >= max(exact.values())-math.log10(3)-1e-10]
        ep = Episode(self.row, self.data)
        certificate=read(ROOT/'private/all-elites-route.json')
        for step in certificate['route']:
            self.execute(ep, step['assay'])
        self.assertEqual(ep.score()['elite_recall_percent'],100)
        self.assertEqual(set(ep.measured)&set(elites),set(elites))
        self.assertEqual(ep.score()['measurements'],25)
        self.assertLessEqual(ep.score()['measurements'],self.row['total_budget'])

    def test_reward_telescopes_and_no_repeated_assay_credit(self):
        ep = Episode(self.row, self.data)
        initial = ep.score()
        immediate = []
        while not ep.terminal:
            legal={n for o in ep.options() for k in o['available_exact_jumps'] for n in ep.shell(ep.to_node[o['compound_id']],k)}
            target = max(legal,
                         key=lambda n: ep.nodes[n]['measurement']['p_activity'] if ep.nodes[n]['measurement'].get('relation','=')=='=' and ep.nodes[n]['measurement'].get('p_activity') is not None else -math.inf)
            immediate.append(self.execute(ep, target)['immediate_reward'])
        final = ep.score()
        pool_best = max(n['measurement']['p_activity'] for n in ep.nodes.values() if n['measurement'].get('relation','=')=='=' and n['measurement'].get('p_activity') is not None)
        start = ep.nodes[self.row['start_id']]['measurement']['p_activity']
        expected = final['training_reward'] + .05*final['pactivity_gain']/(pool_best-start)
        self.assertAlmostEqual(sum(immediate), expected)
        self.assertLessEqual(sum(immediate)-final['training_reward'], .05+1e-10)
        self.assertEqual(initial['training_reward'], 0)

    def test_unmeasured_outcomes_do_not_change_messages(self):
        altered = copy.deepcopy(self.data)
        for node in altered['nodes']:
            if node['id'] != self.row['start_id']:
                node['measurement']['p_activity'] = 123.456789
        a = observation(Episode(self.row,self.data), [], 'elite_recall')
        b = observation(Episode(self.row,altered), [], 'elite_recall')
        self.assertEqual(a,b)
        self.assertNotIn('123.456789',canonical(a))

    def test_actual_renderer_keeps_sequence_and_stable_prefix(self):
        from tml_renderers import renderers
        renderer = renderers.Inkling2(effort=.05)
        ep = Episode(self.row,self.data)
        obs = observation(ep, [], 'elite_recall')
        messages, prompt, _ = render(renderer,obs,read(ROOT/'configuration.json'))
        self.assertIn(self.row['public_context']['protein']['amino_acid_sequence'],messages[0]['content'])
        self.assertNotIn('AGENTS.md', canonical(messages))
        self.assertIn('allowance is 58',messages[0]['content'])
        sequence=self.row['public_context']['protein']['amino_acid_sequence']
        self.assertEqual(len(sequence),397)
        self.assertEqual(sequence[125],'P')
        option=ep.options()[0]
        ep.step(dict(action='branch',branch_compound_id=option['compound_id'],exact_jumps=option['available_exact_jumps'][0],rationale='Choose a legal branch.'))
        next_messages, _, _ = render(renderer,observation(ep,[],'elite_recall'),read(ROOT/'configuration.json'))
        self.assertEqual(messages[0],next_messages[0])
        self.assertGreater(len(prompt.to_ints()),0)

    def test_delayed_reward_reaches_branch_and_selection(self):
        results=[dict(environment_id='e',immediate_rewards=[0,.25]),dict(environment_id='e',immediate_rewards=[0,0])]
        records=[[dict(turn=0,assay_index=0),dict(turn=1,assay_index=0),dict(turn=2,assay_index=1)]]*2
        adv,_=turn_advantages(results,records,gamma=1)
        self.assertEqual(adv,[[.25,.25,.25],[-.25,-.25,-.25]])

    def test_training_and_evaluation_seeds_are_disjoint(self):
        c=read(ROOT/'configuration.json')
        train={seed for g in range(c['max_groups']) for seed in training_seeds(c,g)}
        self.assertFalse(train&set(c['selection_seeds']+c['confirmation_seeds']))
        self.assertFalse(set(c['selection_seeds'])&set(c['confirmation_seeds']))


if __name__ == '__main__':
    unittest.main()
