import copy
from pathlib import Path
import tempfile
import unittest

from run import HERE,freeze,paired_comparison,read


def episode(eid,seed,recall):
    return dict(environment_id=eid,seed=seed,elite_recall_percent=recall,
        starting_elite_recall_percent=0,within_episode_recall_change_pp=recall,
        elite_recovered=recall/10,elite_count=10,training_reward=recall/100,
        pactivity_gain=1,measurements=4,success=recall>0,termination='budget_exhausted')


class ConfirmationTests(unittest.TestCase):
    def test_paired_gain_and_hierarchical_interval(self):
        arms={a:[episode(e,s,v) for e in ['a','b'] for s in range(5)] for a,v in [('base',10),('selected',20)]}
        result=paired_comparison(arms,draws=200)
        self.assertEqual(result['recall_change_pp'],10)
        self.assertEqual(result['paired_hierarchical_bootstrap95'],[10,10])
        self.assertTrue(result['confirmation_pass'])

    def test_unpaired_or_duplicate_results_rejected(self):
        arms={'base':[episode('a',1,0)],'selected':[episode('a',2,10)]}
        with self.assertRaises(ValueError):paired_comparison(arms,draws=10)
        arms['selected']=[episode('a',1,10)];arms['base']*=2
        with self.assertRaises(ValueError):paired_comparison(arms,draws=10)

    def test_zero_or_negative_difference_does_not_open_test_gate(self):
        for selected in [0,10]:
            arms={'base':[episode('a',1,10)],'selected':[episode('a',1,selected)]}
            self.assertFalse(paired_comparison(arms,draws=10)['confirmation_pass'])

    def test_failure_episodes_remain_in_mean(self):
        arms={'base':[episode('a',1,0),episode('a',2,0)],
              'selected':[episode('a',1,100),dict(episode('a',2,0),termination='output_limit')]}
        result=paired_comparison(arms,draws=20)
        self.assertEqual(result['selected']['mean_elite_recall_percent'],50)
        self.assertEqual(result['selected']['output_limits'],1)

    def test_plan_freezes_sources_checkpoints_and_seeds(self):
        plan=read(HERE/'plan.json')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);freeze(path,plan);freeze(path,plan)
            changed=copy.deepcopy(plan);changed['concurrency']=9
            with self.assertRaises(ValueError):freeze(path,changed)
        changed=copy.deepcopy(plan);changed['validation_seeds'][0]=20261201+2000000
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):freeze(Path(tmp),changed)


if __name__=='__main__':unittest.main()
