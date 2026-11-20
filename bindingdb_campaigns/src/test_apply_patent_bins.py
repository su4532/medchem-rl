"""Regression checks for source-bin repairs and preservation of archive evidence."""
import copy,json,math,sqlite3,tempfile,unittest
from pathlib import Path
from apply_patent_bins import repair_record,run
from build_environments import reconcile

class PatentBins(unittest.TestCase):
    def setUp(self):
        self.row={'id':'r1','smiles':'Cc1ccccc1','source_compound_id':'BDBM1',
                  'bindingdb_reactant_set_id':'2','endpoint':'IC50','value':55.,'unit':'nM',
                  'relation':'=','exact':True,'p_activity':7.259637310505756,'original_value_text':'55'}
        self.evidence={'patent':'US1','assay_key':'1_1','endpoint':'IC50'}
        self.mapping={**self.evidence,'rsid':'2','monomer':'1','source_alias':'A','source_patent_bin':'+++',
                      'bindingdb_reported_measurement':copy.deepcopy(self.row),
                      'source_evidence':{'table':'6a','patent_url':'https://example.test/US1'},
                      'recommended_bound_records':[{'value':10,'unit':'nM','relation':'>','exact':False,'p_activity':None,'original_value_text':'>10'},
                                                   {'value':100,'unit':'nM','relation':'<','exact':False,'p_activity':None,'original_value_text':'<100'}]}
    def test_preserves_strict_interval_without_exact_reward(self):
        rows=repair_record(self.row,self.mapping,self.evidence)
        m,error=reconcile(rows)
        self.assertIsNone(error);self.assertIsNone(m['p_activity'])
        self.assertEqual((m['p_activity_lower'],m['p_activity_upper']),(7.,8.))
        self.assertTrue(m['p_activity_lower_strict']);self.assertTrue(m['p_activity_upper_strict'])
        self.assertEqual(rows[0]['bindingdb_original_record'],self.row)
        self.assertEqual(rows[1]['bindingdb_reported_measurement']['original_value_text'],'55')
    def test_identity_or_value_disagreement_cannot_be_repaired(self):
        for field,value in [('source_compound_id','BDBM999'),('value',550.)]:
            row={**self.row,field:value};out=repair_record(row,self.mapping,self.evidence)
            self.assertEqual(len(out),1);self.assertTrue(out[0]['cross_source_discrepancy'])
            self.assertEqual(out[0]['bindingdb_original_record'],row)
    def test_later_source_hold_survives_bin_reapplication(self):
        row=repair_record(self.row,self.mapping,self.evidence)[0]
        row['structure_qualification']='independent later stereo hold'
        row['source_pool_hold']={'qualification_field':'structure_qualification','reason':'independent later stereo hold'}
        again=repair_record(row,self.mapping,self.evidence)
        for item in again:
            self.assertEqual(item['structure_qualification'],row['structure_qualification'])
            self.assertEqual(item['source_pool_hold'],row['source_pool_hold'])
            self.assertEqual(item['bindingdb_original_record'],self.row)
    def test_verified_numeric_retention_preserves_reward_and_later_hold(self):
        mapping={**self.mapping,'action':'retain_verified_numeric','source_value_nM':55.}
        mapping.pop('recommended_bound_records')
        row={**self.row,'structure_qualification':'independent identity hold'}
        fixed=repair_record(row,mapping,self.evidence)
        self.assertEqual(len(fixed),1)
        for key in ['id','value','unit','relation','exact','p_activity','original_value_text','structure_qualification']:
            self.assertEqual(fixed[0][key],row[key])
        self.assertEqual(fixed[0]['source_adjudication_action'],'retain_verified_numeric')
        self.assertEqual(repair_record(fixed[0],mapping,self.evidence),fixed)
        broken=repair_record({**self.row,'p_activity':99.},mapping,self.evidence)
        self.assertEqual(broken[0]['source_adjudication_action'],'quarantine')
        with self.assertRaisesRegex(ValueError,'source and expected export value disagree'):
            repair_record(self.row,{**mapping,'source_value_nM':54.},self.evidence)
    def test_mixed_numeric_bins_and_explicit_holds_accounted_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'data/curated_pools').mkdir(parents=True)
            numeric={**self.row,'id':'r2','bindingdb_reactant_set_id':'3','source_compound_id':'BDBM3','value':6.,'p_activity':9-math.log10(6),'original_value_text':'6.00'}
            held={**self.row,'id':'r3','bindingdb_reactant_set_id':'4','source_compound_id':'BDBM4'}
            numeric_mapping={**self.mapping,'action':'retain_verified_numeric','source_value_nM':6.,'rsid':'3','monomer':'3','bindingdb_reported_measurement':numeric}
            numeric_mapping.pop('recommended_bound_records')
            hold={**self.evidence,'action':'quarantine','rsid':'4','monomer':'4','bindingdb_reported_measurement':held,'reason':'original source alias ambiguity','source_evidence':{'table':'243'}}
            path=root/'data/curated_pools/pool.json'
            pool={'pool_id':'pool','source':'bindingdb_patents','metadata':self.evidence,'records':[self.row,numeric,held]}
            path.write_text(json.dumps(pool))
            db=sqlite3.connect(root/'data/curated.sqlite');db.executescript('CREATE TABLE pools(id TEXT PRIMARY KEY);CREATE TABLE measurements(pool TEXT,record_id TEXT,payload TEXT,PRIMARY KEY(pool,record_id));')
            db.execute('INSERT INTO pools VALUES (?)',('pool',))
            db.executemany('INSERT INTO measurements VALUES (?,?,?)',[('pool',r['id'],json.dumps(r)) for r in pool['records']]);db.commit();db.close()
            maps=root/'maps.json';maps.write_text(json.dumps({'corrections':[self.mapping,numeric_mapping]}))
            holds=root/'holds.json';holds.write_text(json.dumps({'holds':[hold]}))
            result=run(root,[maps,holds],True)
            self.assertEqual(result['counts'],{'original_cells':3,'corrected_original_cells':1,'derived_constraint_rows':2,'removed_midpoint_exact_cells':1,'retained_verified_numeric_cells':1,'quarantined_original_cells':1})
            records=json.loads(path.read_text())['records'];self.assertEqual(len(records),4)
            retained=next(r for r in records if r['id']=='r2')
            self.assertEqual(retained['p_activity'],numeric['p_activity']);self.assertTrue(retained['exact'])
            quarantined=next(r for r in records if r['id']=='r3')
            self.assertEqual(quarantined['source_bin_quarantine_reason'],hold['reason'])
            self.assertEqual(quarantined['source_adjudication_evidence']['table'],'243')
            before=path.read_bytes();self.assertEqual(run(root,[maps,holds],True)['changed_pools'],[])
            self.assertEqual(path.read_bytes(),before)
            db=sqlite3.connect(root/'data/curated.sqlite');stored=[json.loads(x[0]) for x in db.execute('SELECT payload FROM measurements ORDER BY record_id')];db.close()
            self.assertEqual(stored,sorted(records,key=lambda r:r['id']))
            # Contradictory or unknown actions must fail before changing inputs.
            bad=root/'bad.json';bad.write_text(json.dumps({'corrections':[{**numeric_mapping,'action':'impute_point'}]}))
            with self.assertRaisesRegex(ValueError,'unsupported source adjudication action'):run(root,[maps,holds,bad],True)
            self.assertEqual(path.read_bytes(),before)
    def test_file_db_backup_and_second_run_are_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'data/curated_pools').mkdir(parents=True)
            pool={'pool_id':'pool','source':'bindingdb_patents','metadata':self.evidence,'records':[self.row]}
            path=root/'data/curated_pools/pool.json';path.write_text(json.dumps(pool));raw=path.read_bytes()
            db=sqlite3.connect(root/'data/curated.sqlite');db.executescript('CREATE TABLE pools(id TEXT PRIMARY KEY);CREATE TABLE measurements(pool TEXT,record_id TEXT,payload TEXT,PRIMARY KEY(pool,record_id));')
            db.execute('INSERT INTO pools VALUES (?)',('pool',));db.execute('INSERT INTO measurements VALUES (?,?,?)',('pool','r1',json.dumps(self.row)));db.commit();db.close()
            mapping=root/'mapping.json';mapping.write_text(json.dumps({'corrections':[self.mapping]}))
            result=run(root,[mapping],True);self.assertEqual(len(result['changed_pools']),1)
            fixed=json.loads(path.read_text());self.assertEqual(len(fixed['records']),2)
            db=sqlite3.connect(root/'data/curated.sqlite');stored=[json.loads(x[0]) for x in db.execute('SELECT payload FROM measurements ORDER BY record_id')];db.close()
            self.assertEqual(stored,fixed['records'])
            self.assertEqual((root/result['changed_pools'][0]['backup']).read_bytes(),raw)
            after=path.read_bytes();again=run(root,[mapping],True)
            self.assertEqual(again['changed_pools'],[]);self.assertEqual(path.read_bytes(),after)
            db=sqlite3.connect(root/'data/curated.sqlite');db.execute('DELETE FROM measurements');db.commit();db.close()
            restored=run(root,[mapping],True);self.assertTrue(restored['changed_pools'][0]['sqlite_repair_needed'])
            db=sqlite3.connect(root/'data/curated.sqlite');self.assertEqual(db.execute('SELECT count(*) FROM measurements').fetchone()[0],2);db.close()

if __name__=='__main__':unittest.main()
