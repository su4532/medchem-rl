"""Meaningful scoring, atom-mapping and observation-isolation checks."""
import copy
import json
from pathlib import Path
import unittest

from pose_contacts_protocol import score, prompt, prediction_contacts

ROOT=Path(__file__).parent/'pose-contacts-20261115'


class ContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        index=json.loads((ROOT/'private/task-index.json').read_text())
        cls.tasks=[json.loads((ROOT/'private/tasks'/(x['task_id']+'.json')).read_text()) for x in index]

    def test_crystal_oracle_and_empty(self):
        for t in self.tasks:
            s=score({'interactions':t['crystal_interactions']},t)
            self.assertAlmostEqual(s['contact_f1'],1)
            self.assertAlmostEqual(s['distance_tolerant_f1'],1)
            self.assertEqual(score({'interactions':[]},t)['contact_f1'],0)

    def test_invalid_and_false_contacts(self):
        t=self.tasks[0];c=copy.deepcopy(t['crystal_interactions'][0])
        for bad in [dict(c,distance=float('nan')),dict(c,distance=5.1),dict(c,distance=True)]:
            with self.assertRaises(ValueError):score({'interactions':[bad]},t)
        with self.assertRaises(ValueError):score({'interactions':[c,c]},t)
        self.assertEqual(score({'interactions':[dict(c,atom='C9999')]},t)['contact_f1'],0)
        self.assertEqual(score({'interactions':[dict(c,residue_group='Z:ALA9999:BB')]},t)['contact_f1'],0)
        with self.assertRaises(ValueError):score({'interactions':[c],'rationale':'extra'},t)

    def test_global_symmetry_and_distance_penalty(self):
        t=next(t for t in self.tasks if len(t['ligand']['symmetry_permutations'])>1)
        ids=t['ligand']['atom_ids'];p=t['ligand']['symmetry_permutations'][-1];rename=dict(zip(ids,[ids[i] for i in p]))
        equiv=[dict(c,atom=rename[c['atom']]) for c in t['crystal_interactions']]
        self.assertAlmostEqual(score({'interactions':equiv},t)['contact_f1'],1)
        self.assertAlmostEqual(score({'interactions':equiv},t)['distance_tolerant_f1'],1)
        wrong=[dict(c,distance=.1) for c in t['crystal_interactions']]
        s=score({'interactions':wrong},t);self.assertEqual(s['contact_f1'],1);self.assertEqual(s['distance_tolerant_f1'],0)

    def test_context_nested_no_private_provenance(self):
        for t in self.tasks:
            self.assertEqual(len(t['assay_context']),100)
            self.assertEqual(len(set(t['assay_source_node_ids'])),100)
            p=[prompt(t,[],n) for n in [0,1,10,100]]
            base=[x.split('ASSAY RESULTS')[0] for x in p]
            self.assertEqual(len(set(base)),1)
            for text in p:
                for banned in ['crystal_interactions','pdb_id','nearest_compound','source_url','source_records','maximum_environment_similarity']:
                    self.assertNotIn(banned,text)
            poisoned=copy.deepcopy(t);poisoned['crystal_interactions']=[{'PRIVATE_SENTINEL':True}]
            self.assertEqual(prompt(t,[],100),prompt(poisoned,[],100))

    def test_predicted_atom_name_mapping(self):
        # A completed infrastructure pilot, independent of final panel selection.
        t=next(json.loads(p.read_text()) for p in (ROOT/'private/tasks').glob('*.json') if json.loads(p.read_text())['ligand']['ccd']=='I7B')
        p=ROOT/'fold-jobs/pilot/artifacts/fold_87c884e92c283939.cif'
        contacts,mapping=prediction_contacts(t,p)
        self.assertEqual(len(mapping['mapping']),len(t['ligand']['atom_ids']))
        self.assertTrue(all(0<c['distance']<=5 for c in contacts))
        changed=copy.deepcopy(t);changed['proteins'][0]['sequence']='A'*len(t['proteins'][0]['sequence'])
        with self.assertRaises(ValueError):prediction_contacts(changed,p)


if __name__=='__main__':unittest.main()
