import concurrent.futures
import multiprocessing
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'pilot'))
from rdkit import Chem
from medchem_env import graph
from fragment_cache import install


def worker(arguments):
    path,records=arguments
    install(graph,Path(path))
    return graph.build_graph(records),graph.build_graph(records)


class ExactCacheTests(unittest.TestCase):
    def test_cold_warm_concurrent_and_atom_order_equality(self):
        smiles=['CCOc1ccc(C(=O)O)cc1','CCOc1ccc(C(=O)OC)cc1',
            'C[C@@H](O)c1ccccc1','C[C@H](O)c1ccccc1',
            '[2H]C(=O)c1ccccc1','[NH3+]CCc1ccccc1',
            'C/C=C/c1ccccc1','C/C=C\\c1ccccc1','CC(=O)[O-]',
            'C1CCCCC1','[Na+].CC(=O)[O-]','[H]Oc1ccccc1',
            'CC(=O)C','C=C(O)C','CCCCCCCCCCc1ccccc1',
            'C[C@H](F)[C@H](O)C |&1:1,3|']
        records=[dict(id=str(i),smiles=s) for i,s in enumerate(smiles)]
        expected=graph.build_graph(records)
        reordered=[]
        for record in records:
            molecule=Chem.MolFromSmiles(record['smiles'])
            molecule=Chem.RenumberAtoms(molecule,list(reversed(range(molecule.GetNumAtoms()))))
            reordered.append(dict(record,smiles=graph.canonical_structure(molecule)))
        self.assertEqual(expected,graph.build_graph(reordered))
        with tempfile.TemporaryDirectory() as directory:
            path=str(Path(directory)/'concurrent.sqlite')
            with concurrent.futures.ProcessPoolExecutor(max_workers=4,
                    mp_context=multiprocessing.get_context('spawn')) as executor:
                results=list(executor.map(worker,[(path,records),(path,reordered)]*2))
            for cold,warm in results:
                self.assertEqual(expected,cold)
                self.assertEqual(expected,warm)


if __name__=='__main__':
    unittest.main()
