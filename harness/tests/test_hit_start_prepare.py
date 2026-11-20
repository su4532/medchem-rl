import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hit_start_prepare import eligible_nodes, select_start


def node(name, um=None, **measurement):
    if um is not None:
        measurement.update(p_activity=6-math.log10(um), relation='=')
    return dict(id=name, smiles=name, measurement=measurement)


class HitStartTests(unittest.TestCase):
    def test_boundary_and_censored_values(self):
        data = dict(nodes=[node('lower', 3), node('upper', 30), node('middle', 10),
            node('too_strong', 2.999), node('too_weak', 30.001),
            node('bound', p_activity_upper=5, relation='<'),
            node('invalid_bound_point', p_activity=5, relation='>'),
            node('nan', p_activity=float('nan')), node('bool', p_activity=True)])
        self.assertEqual({n['id'] for n in eligible_nodes(data)}, {'lower', 'upper', 'middle'})

    def test_selection_independent_of_order_and_in_band_potency(self):
        nodes = [node('C', 3), node('CC', 10), node('CCC', 30)]
        chosen = select_start('env', nodes)['id']
        changed = copy.deepcopy(nodes[::-1])
        for n in changed:
            n['measurement']['p_activity'] = 5
            n['degree'] = 999
        self.assertEqual(select_start('env', changed)['id'], chosen)
        with self.assertRaises(ValueError):
            select_start('env', [])


if __name__ == '__main__':
    unittest.main()
