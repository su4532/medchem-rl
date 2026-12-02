import copy
import unittest
from common import ROOT, canonical, load_panel, messages, read
from environment import Episode
from oracle_context import oracle_context
from prepare import elites
from run import reflection_template


class OracleTests(unittest.TestCase):
    def test_complete_table_labels_and_edges(self):
        oracle = oracle_context()
        rows, pools = load_panel()
        eid = oracle['environment_id']
        ep = Episode(rows[eid], pools[eid])
        self.assertEqual(len(oracle['compounds']), 58)
        self.assertEqual(len(oracle['undirected_edges']), 589)
        for record in oracle['compounds']:
            node = ep.nodes[ep.to_node[record['compound_id']]]
            self.assertEqual(record['smiles'], node['smiles'])
            self.assertEqual(record['measurement'], node['measurement'])
            self.assertEqual(record['exact_elite'], node['id'] in elites(pools[eid]))
            if record['measurement'].get('relation', '=') != '=':
                self.assertFalse(record['exact_elite'])
        actual = {tuple(sorted((ep.to_id[a],ep.to_id[b]))) for a, ns in ep.adj.items() for b in ns}
        self.assertEqual(set(oracle['undirected_edges']), actual)
        prompt = reflection_template()
        self.assertEqual(prompt.count(canonical(oracle)), 1)
        self.assertLess(len(prompt), read(ROOT/'configuration.json')['reviewer_max_prompt_characters']//2)

    def test_teacher_labels_cannot_change_public_selection_prompt(self):
        rows, pools = load_panel()
        eid = read(ROOT/'panel/splits.json')['train'][0]
        row, data = rows[eid], pools[eid]
        altered = copy.deepcopy(data)
        for node in altered['nodes']:
            if node['id'] != row['start_id']:
                node['measurement']['p_activity'] = 123.456789
        a, b = Episode(row, data), Episode(row, altered)
        option = a.options()[0]
        action = dict(action='branch',branch_compound_id=option['compound_id'],
                      exact_jumps=option['available_exact_jumps'][0],rationale='Inspect available analogs.')
        a.step(action); b.step(action)
        self.assertEqual(messages(a.observation(),'Use measured chemistry.'),
                         messages(b.observation(),'Use measured chemistry.'))
        text = canonical(messages(a.observation(),'Use measured chemistry.'))
        for marker in ('PRIVILEGED', 'elite_compound_ids', 'exact_elite', 'elite_threshold', '123.456789'):
            self.assertNotIn(marker, text)


if __name__ == '__main__':
    unittest.main()
