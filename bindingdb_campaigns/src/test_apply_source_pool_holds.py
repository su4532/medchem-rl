import json,sqlite3,tempfile,unittest
from pathlib import Path
from apply_source_pool_holds import apply

class SourceHolds(unittest.TestCase):
    def fixture(self,directory):
        root=Path(directory);(root/'data/curated_pools').mkdir(parents=True)
        row={'id':'r1','bindingdb_reactant_set_id':'1','value':5.5,'smiles':'CC'}
        pool={'pool_id':'pool','metadata':{'patent':'US1'},'records':[row]}
        path=root/'data/curated_pools/pool.json';path.write_text(json.dumps(pool))
        db=sqlite3.connect(root/'data/curated.sqlite');db.executescript('CREATE TABLE pools(id TEXT PRIMARY KEY);CREATE TABLE measurements(pool TEXT,record_id TEXT,payload TEXT,PRIMARY KEY(pool,record_id));')
        db.execute('INSERT INTO pools VALUES (?)',('pool',));db.execute('INSERT INTO measurements VALUES (?,?,?)',('pool','r1',json.dumps(row)));db.commit();db.close()
        spec=root/'holds.json';hold={'pool_id':'pool','input_file':'data/curated_pools/pool.json','expected_metadata':{'patent':'US1'},'rsids':['1'],'qualification_field':'structure_qualification','reason':'verified identity conflict'}
        spec.write_text(json.dumps([hold]));return root,path,spec,hold
    def test_partial_rsid_match_fails_before_mutation(self):
        with tempfile.TemporaryDirectory() as td:
            root,path,spec,hold=self.fixture(td);before=path.read_bytes();hold['rsids'].append('missing');spec.write_text(json.dumps([hold]))
            with self.assertRaisesRegex(ValueError,'absent'):apply(root,spec)
            self.assertEqual(path.read_bytes(),before)
    def test_missing_qualification_and_stale_db_recover(self):
        with tempfile.TemporaryDirectory() as td:
            root,path,spec,hold=self.fixture(td);apply(root,spec)
            pool=json.loads(path.read_text());del pool['records'][0]['structure_qualification'];path.write_text(json.dumps(pool))
            apply(root,spec);self.assertEqual(json.loads(path.read_text())['records'][0]['structure_qualification'],hold['reason'])
            db=sqlite3.connect(root/'data/curated.sqlite');db.execute('DELETE FROM measurements');db.commit();db.close()
            report=apply(root,spec);self.assertTrue(report['changes'][0]['sqlite_repair_needed'])
            db=sqlite3.connect(root/'data/curated.sqlite');stored=json.loads(db.execute('SELECT payload FROM measurements').fetchone()[0]);db.close()
            self.assertEqual(stored,json.loads(path.read_text())['records'][0])
            self.assertEqual(apply(root,spec)['changes'],[])

if __name__=='__main__':unittest.main()
