import copy
import itertools
import json
from pathlib import Path
import random
import sys
import unittest

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import controls
import priority
from environment import Episode,distances
from train import read,validate_config
from test_recall import fixture


class PriorityTests(unittest.TestCase):
    def test_public_policy_unchanged_when_hidden_measurements_change(self):
        row,data=fixture();other=copy.deepcopy(data)
        for node in other['nodes'][1:]:node['measurement']['p_activity']+=20
        for policy in controls.POLICIES:
            a=Episode(row,data).observation();b=Episode(row,other).observation()
            self.assertEqual(a,b)
            self.assertEqual(controls.action(a,random.Random(5),policy),controls.action(b,random.Random(5),policy))

    def test_bounds_bracket_exact_optimum_on_small_connected_and_disconnected_graphs(self):
        for disconnected in [False,True]:
            row,data=fixture();row=dict(row,environment_id='fixture',total_budget=2)
            if disconnected:data['edges']=data['edges'][:1]
            b=controls.bounds(row,data);ep=Episode(row,data)
            elites=controls.elite_nodes(ep);best=ep.score()['elite_recall_percent']
            # One remaining assay: enumerate all legal branch/distance/endpoints.
            for o in ep.options():
                for k in o['available_exact_jumps']:
                    for n in ep.shell(ep.to_node[o['compound_id']],k):
                        best=max(best,100*len(elites&{row['start_id'],n})/len(elites))
            self.assertLessEqual(b['feasible_oracle_recall_percent'],best)
            self.assertGreaterEqual(b['recall_upper_bound_percent'],best)

    def test_budget_bounds_respect_three_edge_reachability_and_paid_intermediates(self):
        data=dict(nodes=[dict(id=str(i),smiles='C'*(i+1),measurement=dict(p_activity=9. if i in (5,8) else 5.,relation='=')) for i in range(9)],edges=[dict(source=str(i),target=str(i+1)) for i in range(8)])
        row=dict(environment_id='chain',start_id='0',id_key='chain',public_context={})
        for budget,expected in [(2,0.),(3,50.),(4,100.)]:
            b=controls.bounds(dict(row,total_budget=budget),data)
            self.assertEqual(b['recall_upper_bound_percent'],expected)
            self.assertLessEqual(b['feasible_oracle_recall_percent'],expected)
            self.assertLessEqual(len(b['feasible_oracle_measured']),budget)


    def test_controls_use_budget_and_reproduce(self):
        row,data=fixture();row=dict(row,environment_id='fixture')
        for policy in controls.POLICIES:
            a=controls.episode(row,data,4,policy);b=controls.episode(row,data,4,policy)
            self.assertEqual(a,b);self.assertEqual(a['measurements'],row['total_budget'])

    def test_fresh_seeds_and_exact_eight_campaign_replication(self):
        p=read(HERE/'plan.json');c=read(HERE/'replication.json');validate_config(c)
        self.assertEqual(c['max_groups'],8)
        self.assertEqual([c['seed']+2000000+c['evaluation_seed_offset']+i for i in range(c['eval_repeats'])],p['early_confirmation_seeds'])
        self.assertFalse(set(p['early_confirmation_seeds'])&set(p['final_confirmation_seeds']))
        self.assertFalse(set(p['final_confirmation_seeds'])&set(p['test_seeds']))
        self.assertEqual(p['selected_label'],'group-008')
        self.assertNotEqual(c['seed'],read(priority.OLD/'configs/10pct_progress_bonus.json')['seed'])


if __name__=='__main__':unittest.main()
