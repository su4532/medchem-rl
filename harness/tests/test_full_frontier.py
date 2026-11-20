import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from full_frontier import FullFrontierMenu, FullFrontierStopEpisode
from menu import MeasuredPool, InvalidAction
from test_menu import data, edge
from clean_frontier_protocol import public_reference


class FullFrontierTests(unittest.TestCase):
    def make(self, raw=None):
        raw=copy.deepcopy(raw or data(16))
        return FullFrontierStopEpisode(FullFrontierMenu(MeasuredPool(raw),budget=20,id_key='test'))

    def test_all_neighbors_persist_and_only_assays_unlock_new_nodes(self):
        raw=data(16)
        raw['nodes'] += [dict(id='future',smiles='O',measurement={'p_activity':8.}),
                         dict(id='later',smiles='OO',measurement={'p_activity':9.})]
        raw['edges'] += [edge('n0','future'),edge('n1','later')]
        ep=self.make(raw);ids=ep.menu._ids
        initial={c['id'] for c in ep.observation()['candidates']}
        self.assertEqual(initial,{ids[f'n{i}'] for i in range(16)})
        ep.step({'action':ids['n0']})
        after={c['id'] for c in ep.observation()['candidates']}
        self.assertEqual(after,(initial-{ids['n0']})|{ids['future']})
        self.assertNotIn(ids['later'],after)
        # n15 was offered previously and remains legal after a different choice.
        ep.step({'action':ids['n15']})
        ep.step({'action':ids['n1']})
        self.assertIn(ids['later'],{c['id'] for c in ep.observation()['candidates']})
        with self.assertRaises(InvalidAction):ep.step({'action':ids['n0']})

    def test_replay_stop_reward_and_private_label_boundary(self):
        raw=data(16);altered=copy.deepcopy(raw)
        altered['nodes'][-1]['measurement']['p_activity']=100.
        a,b=self.make(raw),self.make(altered)
        for node in ['n0','n1']:
            self.assertEqual(a.observation(),b.observation())
            action={'action':a.menu._ids[node]}
            self.assertEqual(a.step(action),b.step(action))
        self.assertEqual(a.evaluation()['net_reward'],a.evaluation()['improvement']-.02)
        restored=FullFrontierStopEpisode.restore(a.pool,a.state())
        self.assertEqual(restored.observation(),a.observation())
        a.step({'action':'STOP'})
        self.assertEqual(a.observation()['candidates'],[])
        self.assertEqual(FullFrontierStopEpisode.restore(a.pool,a.state()).observation(),a.observation())

    def test_reference_fields_removed_from_public_input_only(self):
        raw=dict(name='Example',isomeric_smiles='C',target='T',evidence_type='functional',
            source_assay_scope='assay',source='private provenance',background_activity='activity',
            context_limitation='limitation')
        result=public_reference(raw)
        self.assertEqual(set(result),{'name','isomeric_smiles','target','evidence_type','source_assay_scope'})
        self.assertIn('source',raw)


if __name__=='__main__':unittest.main()
