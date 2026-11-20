import contextlib,io,json,tempfile,unittest,hashlib
from pathlib import Path
from unittest.mock import patch
import audit_provenance as subject
class VerifiedFamilies(unittest.TestCase):
 def fixture(self,tmp):
  root=Path(tmp)
  families=[{'program_id':'IRE1_test','audited_publications':['US9040714B2','US9693992B2'],'same_program_related_publications':['WO2011127070A2'],'bindingdb_patent_keys':['US9040714','US9693992'],'limitations':['Conflicting values retained.']},{'program_id':'P2X7_test','audited_publications':['US10774051B2','US11124486B2'],'bindingdb_patent_keys':['US10774051','US11124486'],'limitations':['Some family structures and measurements differ.']}]
  for rel,family in zip(subject.VERIFIED_FAMILY_FILES,families):
   p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(family))
  return root,families
 def test_each_family_has_only_its_own_members_and_evidence(self):
  with tempfile.TemporaryDirectory() as tmp:
   root,_=self.fixture(tmp);evidence,mapping=subject.load_verified_families(root)
   self.assertEqual(evidence[0]['publication_keys'],['patent:US9040714','patent:US9693992','patent:WO2011127070'])
   self.assertEqual(evidence[1]['publication_keys'],['patent:US10774051','patent:US11124486'])
   self.assertFalse(set(evidence[0]['publication_keys'])&set(evidence[1]['publication_keys']))
   for e in evidence:
    self.assertEqual(e['evidence_sha256'],hashlib.sha256((root/e['evidence_file']).read_bytes()).hexdigest())
    self.assertTrue(all(mapping[k]==e['key'] for k in e['publication_keys']))
 def test_missing_declared_evidence_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   root,_=self.fixture(tmp);(root/subject.VERIFIED_FAMILY_FILES[1]).unlink()
   with self.assertRaisesRegex(FileNotFoundError,'Required reviewed'):subject.load_verified_families(root)
 def test_conflicting_publication_membership_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   root,families=self.fixture(tmp);families[1]['audited_publications'].append('US9040714B2');(root/subject.VERIFIED_FAMILY_FILES[1]).write_text(json.dumps(families[1]))
   with self.assertRaisesRegex(ValueError,'conflicting'):subject.load_verified_families(root)
 def test_duplicate_family_identifier_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   root,families=self.fixture(tmp);families[1]['program_id']=families[0]['program_id'];(root/subject.VERIFIED_FAMILY_FILES[1]).write_text(json.dumps(families[1]))
   with self.assertRaisesRegex(ValueError,'Duplicate'):subject.load_verified_families(root)
 def test_invalid_publication_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   root,families=self.fixture(tmp);families[1]['audited_publications'].append('not a patent');(root/subject.VERIFIED_FAMILY_FILES[1]).write_text(json.dumps(families[1]))
   with self.assertRaisesRegex(ValueError,'valid patent'):subject.load_verified_families(root)
 def test_actual_union_preserves_separate_assays_and_family_attribution(self):
  with tempfile.TemporaryDirectory() as tmp:
   root,_=self.fixture(tmp)
   for d in ['data/pools','data/curated_pools','reports','src']:(root/d).mkdir(parents=True,exist_ok=True)
   (root/'src/build_environments.py').write_text("VERSION='bindingdb-environments-v5'\n")
   docs=['US9040714','US9693992','US10774051','US11124486','US99999999']
   before={}
   for i,doc in enumerate(docs):
    pool={'pool_id':'pool'+str(i),'source':'bindingdb_patents','metadata':{'document':doc,'patent':doc,'collection_id':'bindingdb_patents','assay_key':str(i)+'_1','endpoint':'IC50 (nM)'},'records':[{'id':'r'+str(i),'bindingdb_reactant_set_id':str(i),'smiles':'CC','value':i+1}]};p=root/'data/curated_pools'/(pool['pool_id']+'.json')
    if i==2:
     pool['records'][0].update(source_original_record_id='r2',source_adjudication_action='replace_with_source_bounds');pool['records'].append({**pool['records'][0],'id':'r2bound'})
    p.write_text(json.dumps(pool));before[p.name]=p.read_bytes()
   with patch.object(subject,'ROOT',root),contextlib.redirect_stdout(io.StringIO()):subject.run()
   result=json.loads((root/'reports/provenance_groups.json').read_text());mapping=result['pool_id_to_group'];self.assertEqual(mapping['pool0'],mapping['pool1']);self.assertEqual(mapping['pool2'],mapping['pool3']);self.assertNotEqual(mapping['pool0'],mapping['pool2']);self.assertNotEqual(mapping['pool2'],mapping['pool4']);self.assertEqual(result['summary']['source_pool_counts']['bindingdb_patents'],5)
   self.assertEqual(before,{p.name:p.read_bytes() for p in (root/'data/curated_pools').glob('*.json')});self.assertEqual(len(result['verified_patent_family_evidence'][1]['publication_keys']),2)
   inv=json.loads((root/'reports/curated_pool_inventory.json').read_text());p2=next(x for x in inv if x['pool_id']=='pool2');self.assertEqual((p2['rows'],p2['original_cells'],p2['derived_constraint_rows']),(2,1,2))
   with patch.object(subject,'ROOT',root),contextlib.redirect_stdout(io.StringIO()):subject.run()
   self.assertEqual(inv,json.loads((root/'reports/curated_pool_inventory.json').read_text()))
   self.assertTrue(list((root/'reports/snapshots').glob('curated_pool_inventory__*.json')))
if __name__=='__main__':unittest.main()
