import math
import unittest

from build import elite_score
from collect import wanted


class EliteRecallTests(unittest.TestCase):
    def pool(self):
        return dict(nodes=[dict(id=k,measurement=dict(p_activity=v,relation=relation)) for k,v,relation in
            [('start',5.,'='),('best',8.,'='),('tie',8.-math.log10(3),'='),('bound',99.,'>')]])

    def test_global_pool_and_boundary(self):
        r=elite_score(self.pool(),['start','tie'],'start')
        self.assertEqual(r['elite_count'],2)
        self.assertEqual(r['elite_recall_percent'],50)
        self.assertEqual(r['hit'],1)
        self.assertEqual(r['starting_elite_recall_percent'],0)

    def test_unmeasured_best_does_not_make_start_elite(self):
        r=elite_score(self.pool(),['start'],'start')
        self.assertEqual(r['elite_recall_percent'],0)
        self.assertEqual(r['measurements'],1)

    def test_duplicates_unknowns_and_start_are_rejected(self):
        for measured in [['start','best','best'],['start','unknown'],['best','start']]:
            with self.assertRaises(ValueError):elite_score(self.pool(),measured,'start')

    def test_all_elites_recovered_and_censoring_excluded(self):
        r=elite_score(self.pool(),['start','best','tie','bound'],'start')
        self.assertEqual(r['elite_recall_percent'],100)
        self.assertEqual(r['gain'],3)


class RestoreSelectionTests(unittest.TestCase):
    def entry(self,path,size=100):return dict(path=path,bytes=size)

    def test_eval_records_and_metadata_selected(self):
        for path in ['rl_tinker_fixed10pct_20261128/results/updates-100/sample-01/result.json',
                     'rl_recovery_resume/evaluations/shaped-rl-100.json']:
            self.assertTrue(wanted(self.entry(path)))

    def test_model_traces_weights_and_frozen_source_not_restored(self):
        for path in ['run/decisions/turn-01/result.json','run/checkpoints/metadata.json',
                     'run/source/experiment.json','run/results/train/group-001/sample-01/result.json',
                     'run/results/final/sample-01/turn-001.json','run/weights.safetensors']:
            self.assertFalse(wanted(self.entry(path)))


if __name__=='__main__':unittest.main()
