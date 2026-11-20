import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from decile_start_prepare import decile_candidates, choose


def node(name, um=None, **measurement):
    if um is not None:
        measurement.update(p_activity=6-math.log10(um),relation='=')
    return dict(id=name,smiles=name,measurement=measurement)


class DecileStartTests(unittest.TestCase):
    def test_strict_cutoff_and_filter_before_ranking(self):
        nodes=[node(str(i),i) for i in range(1,21)]
        nodes += [node('at_cutoff',100),node('above_cutoff',200),
                  node('weak_bound',p_activity_upper=5,relation='<'),
                  node('strong_bound',p_activity_lower=8,relation='>'),
                  node('malformed',p_activity=6,relation='<'),
                  node('nan',p_activity=float('nan')),node('bool',p_activity=True)]
        eligible,candidates,_=decile_candidates(dict(nodes=nodes))
        self.assertEqual(len(eligible),20)
        self.assertEqual({n['id'] for n in candidates},{'19','20'})
        eligible,_,_=decile_candidates(dict(nodes=[node('just_below',99.999)]))
        self.assertEqual(len(eligible),1)

    def test_round_up_and_include_boundary_ties(self):
        nodes=[node(str(i),1) for i in range(20)] + [node('weakest',2)]
        eligible,candidates,_=decile_candidates(dict(nodes=nodes))
        self.assertEqual(len(eligible),21)
        self.assertEqual(len(candidates),21)
        # Only two qualify without boundary ties, rounding 11/10 upwards.
        nodes=[node(str(i),i) for i in range(1,12)]
        self.assertEqual(len(decile_candidates(dict(nodes=nodes))[1]),2)

    def test_empty_and_small_populations(self):
        self.assertEqual(decile_candidates(dict(nodes=[node('dead',100)])),([],[],None))
        self.assertEqual(len(decile_candidates(dict(nodes=[node('only',1)]))[1]),1)
        with self.assertRaises(ValueError): choose('env',[])

    def test_order_independent_reproducible_sampling(self):
        nodes=[node(str(i),i) for i in range(1,31)]
        selected=choose('env',decile_candidates(dict(nodes=nodes))[1])['id']
        reversed_nodes=copy.deepcopy(nodes[::-1])
        for n in reversed_nodes:n['degree']=999
        self.assertEqual(choose('env',decile_candidates(dict(nodes=reversed_nodes))[1])['id'],selected)


if __name__ == '__main__':unittest.main()
