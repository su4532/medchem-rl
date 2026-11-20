"""Scoped regrouping tests using temporary copies of the reviewed real pools."""
import hashlib,json,os,sqlite3,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import repair_p2x7_organism as subject
ROOT=Path(__file__).resolve().parents[1]
class P2X7Merge(unittest.TestCase):
 def fixture(self,tmp,qualification=False):
  root=Path(tmp);(root/'data/curated_pools').mkdir(parents=True);(root/'reports').mkdir()
  spec=json.loads((ROOT/'reports/P2X7_organism_merge_spec.json').read_text())
  db=sqlite3.connect(root/'data/curated.sqlite');db.executescript('CREATE TABLE pools(id TEXT PRIMARY KEY,source TEXT,metadata TEXT);CREATE TABLE measurements(pool TEXT,record_id TEXT,payload TEXT,PRIMARY KEY(pool,record_id));')
  originals={}
  for item in spec['inputs']+[spec['continuation']]:
   pid=item['pool_id'];obj=json.loads((ROOT/'data/curated_pools'/(pid+'.json')).read_text())
   if qualification and pid in subject.OLD_IDS:obj['records'][0]['structure_qualification']='preserve existing review qualification';obj['records'][0]['arbitrary_provenance']={'source':'sentinel'}
   raw=subject.encoded(obj).encode();path=root/'data/curated_pools'/(pid+'.json');path.write_bytes(raw);item['sha256']=subject.sha(raw);originals[pid]=obj
   db.execute('INSERT INTO pools VALUES (?,?,?)',(pid,obj['source'],subject.encoded(obj['metadata'])))
   db.executemany('INSERT INTO measurements VALUES (?,?,?)',[(pid,r['id'],subject.encoded(r)) for r in obj['records']])
  db.commit();db.close()
  for ev in spec['evidence']:
   dest=root/ev['file'];dest.parent.mkdir(parents=True,exist_ok=True);os.link(ROOT/ev['file'],dest)
  sp=root/'reports/P2X7_organism_merge_spec.json';sp.write_text(json.dumps(spec,indent=2));return root,sp,spec,originals
 def snapshot(self,root):
  files={p.name:subject.sha(p.read_bytes()) for p in (root/'data/curated_pools').glob('*.json')}
  db=sqlite3.connect(root/'data/curated.sqlite');rows={t:db.execute('SELECT * FROM '+t+' ORDER BY 1,2').fetchall() for t in ['pools','measurements']};db.close();return files,rows
 def test_dry_run_has_no_mutations(self):
  with tempfile.TemporaryDirectory() as tmp:
   root,sp,_,_=self.fixture(tmp);before=self.snapshot(root);result=subject.repair(root,sp)
   self.assertEqual(result['source_rows'],1232);self.assertEqual(before,self.snapshot(root));self.assertFalse((root/'data/source_adjudication_backups').exists())
 def test_complete_record_preservation_and_idempotence(self):
  with tempfile.TemporaryDirectory() as tmp:
   root,sp,spec,originals=self.fixture(tmp,True);result=subject.repair(root,sp,True);path=root/'data/curated_pools'/(result['new_pool_id']+'.json');merged=json.loads(path.read_text());byid={r['id']:r for r in merged['records']}
   for item in spec['inputs']:
    for original in originals[item['pool_id']]['records']:
     actual=dict(byid[original['id']]);provenance=actual.pop('source_organism_provenance');self.assertEqual(actual,original);self.assertEqual(provenance,{'original_organism':item['original_organism'],'original_pool_id':item['pool_id']})
   self.assertEqual(result['organism_counts'],{'Human':1149,'Homo sapiens':83});self.assertEqual(merged['metadata']['organism'],'Homo sapiens')
   before=self.snapshot(root);subject.repair(root,sp,True);self.assertEqual(before,self.snapshot(root));self.assertTrue(all(not (root/'data/curated_pools'/(pid+'.json')).exists() for pid in subject.OLD_IDS))
   self.assertEqual(json.loads((root/'data/curated_pools'/(subject.CONTINUATION+'.json')).read_text()),originals[subject.CONTINUATION])
 def test_recover_interruption_after_sqlite_commit(self):
  with tempfile.TemporaryDirectory() as tmp:
   root,sp,_,_=self.fixture(tmp);result=subject.repair(root,sp);real=subject.atomic_write
   def fail_output(path,raw):
    if path.name==result['new_pool_id']+'.json':raise OSError('simulated interrupted file write')
    return real(path,raw)
   with patch.object(subject,'atomic_write',side_effect=fail_output):
    with self.assertRaises(OSError):subject.repair(root,sp,True)
   repaired=subject.repair(root,sp,True);self.assertEqual(repaired['status'],'complete');self.assertTrue(repaired['previous_state']['merged_complete']);self.assertFalse(repaired['previous_state']['originals_present'])
 def test_recover_interruption_before_file_retirement(self):
  with tempfile.TemporaryDirectory() as tmp:
   root,sp,_,_=self.fixture(tmp)
   with patch.object(subject,'retire_originals',side_effect=OSError('simulated retirement failure')):
    with self.assertRaises(OSError):subject.repair(root,sp,True)
   self.assertEqual(subject.repair(root,sp,True)['status'],'complete')
 def test_source_hash_change_rejected_without_mutation(self):
  with tempfile.TemporaryDirectory() as tmp:
   root,sp,spec,_=self.fixture(tmp);path=root/'data/curated_pools'/(spec['inputs'][0]['pool_id']+'.json');path.write_bytes(path.read_bytes()+b' ');before=self.snapshot(root)
   with self.assertRaisesRegex(ValueError,'hash mismatch'):subject.repair(root,sp,True)
   self.assertEqual(before,self.snapshot(root));self.assertFalse((root/'data/source_adjudication_backups').exists())
 def test_other_metadata_difference_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   root,sp,spec,_=self.fixture(tmp);item=spec['inputs'][0];path=root/'data/curated_pools'/(item['pool_id']+'.json');obj=json.loads(path.read_text());obj['metadata']['pH']='7';raw=subject.encoded(obj).encode();path.write_bytes(raw);item['sha256']=subject.sha(raw);sp.write_text(json.dumps(spec));before=self.snapshot(root)
   with self.assertRaisesRegex(ValueError,'Non-organism'):subject.repair(root,sp,True)
   self.assertEqual(before,self.snapshot(root))
 def test_post_transform_change_is_not_rolled_back(self):
  with tempfile.TemporaryDirectory() as tmp:
   root,sp,_,_=self.fixture(tmp);r=subject.repair(root,sp,True);path=root/'data/curated_pools'/(r['new_pool_id']+'.json');obj=json.loads(path.read_text());obj['records'][0]['structure_qualification']='later review hold';path.write_text(json.dumps(obj));before=self.snapshot(root)
   with self.assertRaisesRegex(ValueError,'changed downstream'):subject.repair(root,sp,True)
   self.assertEqual(before,self.snapshot(root))
 def test_actual_interval_repairs_and_later_holds_are_not_rolled_back(self):
  from apply_patent_bins import run as apply_bins
  with tempfile.TemporaryDirectory() as tmp:
   root,sp,_,_=self.fixture(tmp);r=subject.repair(root,sp,True)
   mapping=ROOT/'audits/patent/recovered/P2X7-recommended-corrections.json'
   repaired=apply_bins(root,[mapping],True)
   self.assertEqual(repaired['counts']['original_cells'],2464)
   self.assertEqual(repaired['counts']['retained_verified_numeric_cells'],261)
   self.assertEqual(repaired['counts']['corrected_original_cells'],2151)
   self.assertEqual(repaired['counts']['quarantined_original_cells'],52)
   path=root/'data/curated_pools'/(r['new_pool_id']+'.json');obj=json.loads(path.read_text())
   for row in obj['records']:
    self.assertIn('source_organism_provenance',row.get('bindingdb_original_record',row))
   held=obj['records'][0];held['structure_qualification']='later external hold after interval reconciliation';path.write_text(json.dumps(obj))
   db=sqlite3.connect(root/'data/curated.sqlite');db.execute('UPDATE measurements SET payload=? WHERE pool=? AND record_id=?',(json.dumps(held),r['new_pool_id'],held['id']));db.commit();db.close();before=self.snapshot(root)
   with self.assertRaisesRegex(ValueError,'changed downstream'):subject.repair(root,sp,True)
   self.assertEqual(before,self.snapshot(root))
 def test_missing_merged_sqlite_row_recovers(self):
  with tempfile.TemporaryDirectory() as tmp:
   root,sp,_,_=self.fixture(tmp);r=subject.repair(root,sp,True);db=sqlite3.connect(root/'data/curated.sqlite');db.execute('DELETE FROM measurements WHERE pool=? AND record_id=(SELECT min(record_id) FROM measurements WHERE pool=?)',(r['new_pool_id'],r['new_pool_id']));db.commit();db.close();r=subject.repair(root,sp,True);self.assertFalse(r['previous_state']['merged_complete']);self.assertEqual(r['status'],'complete')
 def test_backup_payload_corruption_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   root,sp,_,_=self.fixture(tmp);r=subject.repair(root,sp,True);backup=root/r['backup_directory']/'sqlite_original_rows.json';obj=json.loads(backup.read_text());row=json.loads(obj['measurements'][0][2]);row['value']=999;obj['measurements'][0][2]=json.dumps(row);backup.write_text(json.dumps(obj));before=self.snapshot(root)
   with self.assertRaisesRegex(ValueError,'backup records differ'):subject.repair(root,sp,True)
   self.assertEqual(before,self.snapshot(root))
if __name__=='__main__':unittest.main()
