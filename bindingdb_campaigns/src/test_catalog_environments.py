"""Trust-chain regression tests using one real independently audited environment."""
import copy,json,math,shutil,tempfile,unittest
from pathlib import Path
from catalog_environments import ROOT,catalog,fitness,reward_resolution,sha,source_holds,source_notices
from inspect_catalog import source_notice_text,source_validation_text
from catalog_qualifications import core_confidence,source_validation,load_source_validation
CRITERIA={'min_nodes':50,'min_exact_nodes':20,'min_exact_fraction':.5,'min_diameter':4,'min_pactivity_range':1.}
class CatalogGateTests(unittest.TestCase):
 def setUp(self):
  current=json.loads((ROOT/'reports/environment_catalog.json').read_text());self.row=min(current['environments'],key=lambda x:x['nodes']);self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)/'bindingdb_campaigns';r=self.row
  for rel in ['src/validate_environments.py',r['environment_file'],r['pool_file'],r['audit_file']]:
   dest=self.root/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,dest)
  runtime=self.root.parent/'pilot/medchem_env/runtime.py';runtime.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT.parent/'pilot/medchem_env/runtime.py',runtime)
  self.report=copy.deepcopy(json.loads((ROOT/'reports/pool_builds'/(r['pool_id']+'.json')).read_text()));self.report['environments']=[x for x in self.report['environments'] if x['environment_id']==r['environment_id']]
  self.report_path=self.root/'reports/pool_builds'/(r['pool_id']+'.json');self.report_path.parent.mkdir(parents=True,exist_ok=True);self.write(self.report_path,self.report)
  prov=json.loads((ROOT/'reports/provenance_groups.json').read_text());gid=prov['pool_id_to_group'][r['pool_id']];self.write(self.root/'reports/provenance_groups.json',{'pool_id_to_group':{r['pool_id']:gid},'groups':[x for x in prov['groups'] if x['group_id']==gid]})
 def tearDown(self):self.tmp.cleanup()
 def write(self,path,data):path.write_text(json.dumps(data))
 def run_catalog(self):return catalog(self.root,'bindingdb-environments-v5',CRITERIA)
 def test_current_evidence_admitted(self):self.assertEqual(self.run_catalog()['valid_audited_environments'],1)
 def test_nonblocking_notice_survives_catalog_serialization(self):
  path=self.root/'reports/provenance_groups.json';data=json.loads(path.read_text());data['groups'][0].setdefault('source_document_keys',[]).append('patent:US10774051');self.write(path,data)
  notice={'patent':'US10774051','exclude_from_reward_recommendation':False,'reason':'Source intervals corrected; chemical drawings only spot checked.','status':'reviewed_partial_source_scope'}
  self.write(self.root/'reports/catalog_source_review_overrides.json',{'holds':[notice]})
  self.assertEqual(self.run_catalog()['valid_audited_environments'],1)
  row=json.loads((self.root/'reports/environment_catalog.json').read_text())['environments'][0]
  self.assertEqual(row['source_review_notices'],[notice]);self.assertEqual(row['source_review_holds'],[])
  self.assertIn(notice['reason'],source_notice_text(row))
 def test_stale_source_hash_rejected(self):
  p=self.root/self.row['pool_file'];p.write_text(p.read_text()+' ');s=self.run_catalog();self.assertEqual(s['valid_audited_environments'],0);self.assertEqual(s['build_dispositions']['stale_input_hash'],1)
 def test_embedded_source_change_rejected_even_if_report_updated(self):
  p=self.root/self.row['pool_file'];data=json.loads(p.read_text());eid=json.loads((self.root/self.row['environment_file']).read_text())['nodes'][0]['measurement']['source_records'][0]['id']
  next(r for r in data['records'] if r['id']==eid)['value']=12345678;self.write(p,data);self.report['input_sha256']=sha(p.read_bytes());self.write(self.report_path,self.report)
  self.assertEqual(self.run_catalog()['rejection_counts']['embedded_source_record_mismatch'],1)
 def test_stale_environment_audit_rejected(self):
  p=self.root/self.row['environment_file'];p.write_text(p.read_text()+' ');self.assertEqual(self.run_catalog()['rejection_counts']['stale_environment_audit_hash'],1)
 def test_stale_validator_rejected(self):
  p=self.root/'src/validate_environments.py';p.write_text(p.read_text()+'\n');self.assertEqual(self.run_catalog()['rejection_counts']['stale_validator_hash'],1)
 def test_failed_runtime_section_rejected(self):
  p=self.root/self.row['audit_file'];a=json.loads(p.read_text());a['runtime']['passed']=False;self.write(p,a);self.assertEqual(self.run_catalog()['rejection_counts']['failed_independent_audit'],1)
 def test_incomplete_build_rejected(self):
  self.report['status']='incomplete';self.write(self.report_path,self.report);self.assertEqual(self.run_catalog()['valid_audited_environments'],0)
 def test_complete_report_with_computational_failure_rejected(self):
  self.report['computational_failures']=[{'stage':'core_proposal','error':'timeout'}];self.write(self.report_path,self.report);self.assertEqual(self.run_catalog()['valid_audited_environments'],0)
class RewardFitnessTests(unittest.TestCase):
 def test_large_entirely_censored_graph_excluded(self):self.assertFalse(fitness(364,0,6,None,CRITERIA)[1])
 def test_constant_exact_reward_excluded(self):self.assertFalse(fitness(300,300,10,0,CRITERIA)[1])
 def test_decade_midpoint_encoding_flagged(self):self.assertTrue(reward_resolution([9-math.log10(v) for v in [5.5,55,550]*94])['source_review_required'])
 def test_varied_values_not_mistaken_for_midpoint_encoding(self):self.assertFalse(reward_resolution([9-math.log10(v) for v in range(1,301)])['suspicious_decade_midpoints'])
 def test_non_decade_midpoints_require_review(self):
  r=reward_resolution([9-math.log10(v) for v in [10500]*217+[625]*153+[175]*91]);self.assertFalse(r['suspicious_decade_midpoints']);self.assertTrue(r['low_cardinality_exact_values']);self.assertTrue(r['source_review_required'])
 def test_small_exact_sample_is_not_flagged_for_low_cardinality_alone(self):self.assertFalse(reward_resolution([3.2,4.2]*5)['low_cardinality_exact_values'])
class QualificationTests(unittest.TestCase):
 def test_drawing_scope_distinguishes_source_assay_from_component(self):
  for checks in [[],[{'alias':'I-0020'}]]:
   text=source_validation_text({'source_validation':{'display_label':'Three original structures spot checked','represented_original_structure_spot_checks':checks}})
   self.assertTrue(text.startswith('Source-assay review: '));self.assertIn(str(len(checks))+' of those original-drawing spot checks lie in this environment',text)
 def test_nonblocking_source_notice_preserved_without_reinstating_hold(self):
  group={'source_document_keys':['patent:US10774051','patent:US11124486']};notices=[{'patent':'US10774051','assay_keys':['9358_1'],'exclude_from_reward_recommendation':False,'reason':'Numeric table retained; source intervals preserve bounds; selected drawings checked.'}]
  self.assertEqual(source_notices(group,notices,'9358_1'),notices);self.assertEqual(source_holds(group,notices,'9358_1'),[])
  self.assertEqual(source_notices(group,notices,'10156_1'),[])
  self.assertIn(notices[0]['reason'],source_notice_text({'source_review_notices':notices}))
  self.assertTrue(source_notice_text({'source_review_notices':notices}).startswith('Source qualification: '))
 def test_blocking_and_nonblocking_notices_are_both_visible(self):
  group={'source_document_keys':['patent:US10774051']};notices=[{'patent':'US10774051','exclude_from_reward_recommendation':flag,'reason':str(flag)} for flag in [False,True]]
  self.assertEqual(source_notices(group,notices),notices);self.assertEqual(source_holds(group,notices),[notices[1]])
  self.assertIn('Recommendation held: True',source_notice_text({'source_review_notices':notices}))
 def test_source_hold_does_not_spill_into_unrelated_assay(self):
  group={'source_document_keys':['patent:US10093646']};holds=[{'patent':'US10093646','assay_keys':['744_1'],'exclude_from_reward_recommendation':True}]
  self.assertEqual(source_holds(group,holds,'744_1'),holds);self.assertEqual(source_holds(group,holds,'unrelated_SHP2'),[])
 def test_generic_phenyl_core_warns_without_becoming_a_validity_failure(self):
  e={'metadata':{'source_series':'unspecified','series_audit':{'core_atoms':6,'core_smarts':'[#6]1:[#6]:[#6]:[#6]:[#6]:[#6]:1'}},'nodes':[{'heavy_atoms':12},{'heavy_atoms':30}]};r=core_confidence(e)
  self.assertTrue(r['generic_phenyl_core']);self.assertTrue(r['inferred_core_below_8_heavy_atoms']);self.assertEqual(r['minimum_core_fraction_of_molecule_heavy_atoms'],.2);self.assertEqual(r['median_core_fraction_of_molecule_heavy_atoms'],.35);self.assertFalse(r['used_to_exclude_from_sequential_view'])
 def test_nine_atom_heterobicyclic_core_not_arbitrarily_excluded(self):
  e={'metadata':{'source_series':'unspecified','series_audit':{'core_atoms':9,'core_smarts':'c1ccc2[nH]ncc2c1'}},'nodes':[{'heavy_atoms':30}]};r=core_confidence(e)
  self.assertEqual(r['core_heavy_atoms'],9);self.assertFalse(r['generic_phenyl_core']);self.assertFalse(r['inferred_core_below_8_heavy_atoms']);self.assertFalse(r['used_to_exclude_from_sequential_view'])
 def test_pim_source_scope_distinguishes_numeric_and_drawing_validation(self):
  evidence,_=load_source_validation(ROOT);r=source_validation({'document':'US9260425','assay_key':'7626_1'},{},[{'bindingdb_reactant_set_id':'365193'},{'bindingdb_reactant_set_id':'365199'}],evidence)
  self.assertTrue(r['numeric_alias_unit_audit']);self.assertFalse(r['full_original_drawing_identity_audit']);self.assertFalse(r['source_gold']);self.assertEqual(r['represented_rsid_dispositions'],{'retain':1,'retain_with_alias_ambiguity':1})
 def test_pim_hold_remains_explicit_even_without_record_flags(self):
  evidence,_=load_source_validation(ROOT);r=source_validation({'document':'US9260425','assay_key':'7626_1'},{},[{'bindingdb_reactant_set_id':'365308'}],evidence);self.assertEqual(r['held_rsids_represented'],['365308'])
 def test_p2x3_source_scope_and_original_drawing_limits(self):
  evidence,files=load_source_validation(ROOT);pid='bindingdb_patents_fb6c779faeae575e';digest=evidence['US9718790']['verified_inputs'][pid]
  r=source_validation({'document':'US9718790','assay_key':'398_1'},{},[{'bindingdb_reactant_set_id':'504272'}],evidence,pool_id=pid,pool_sha256=digest)
  self.assertTrue(r['numeric_alias_unit_audit']);self.assertFalse(r['full_original_drawing_identity_audit']);self.assertFalse(r['source_gold']);self.assertEqual(len(r['represented_original_structure_spot_checks']),1)
  self.assertEqual(r['audit_source_totals']['retained_exact'],2218);self.assertEqual(r['audit_source_totals']['retained_bounds'],8)
  rat=source_validation({'document':'US9718790','assay_key':'398_2'},{},[{'bindingdb_reactant_set_id':'504272'}],evidence,pool_id=pid,pool_sha256=digest)
  self.assertFalse(rat['numeric_alias_unit_audit']);self.assertEqual(rat['status'],'no_original_source_audit_declared')
  self.assertTrue(any(p['file'].endswith('P2X3-record-dispositions.json') and len(p['sha256'])==64 for p in files))
 def test_repaired_source_application_hash_must_match(self):
  evidence,_=load_source_validation(ROOT);r=source_validation({'document':'US9718790','assay_key':'398_1'},{},[{'bindingdb_reactant_set_id':'504272'}],evidence,pool_id='bindingdb_patents_fb6c779faeae575e',pool_sha256='0'*64)
  self.assertFalse(r['numeric_alias_unit_audit']);self.assertEqual(r['unmapped_rsids'],['504272']);self.assertEqual(r['status'],'source_application_evidence_input_hash_mismatch')
 def test_p2x7_source_cells_deduplicate_constraints_and_preserve_holds(self):
  evidence,_=load_source_validation(ROOT);audit=evidence['US10774051'];pid='bindingdb_patents_fd48421a065e147c';digest=audit['verified_inputs'][pid]
  numeric=next(r['rsid'] for r in audit['records'] if r['action']=='retain_verified_numeric');bounded=next(r['rsid'] for r in audit['records'] if r['action']=='replace_with_source_bounds');held=next(r['rsid'] for r in audit['records'] if r['action']=='quarantine')
  embedded=[{'bindingdb_reactant_set_id':r} for r in [numeric,bounded,bounded,held,'unknown']]
  r=source_validation({'document':'US10774051','assay_key':'9358_1'},{},embedded,evidence,pool_id=pid,pool_sha256=digest)
  self.assertEqual(r['represented_unique_rsids'],4);self.assertEqual(r['represented_rsid_dispositions']['replace_with_source_bounds'],1);self.assertEqual(r['held_rsids_represented'],[held]);self.assertEqual(r['unmapped_rsids'],['unknown'])
  self.assertTrue(r['numeric_alias_unit_audit']);self.assertTrue(r['source_interval_audit']);self.assertFalse(r['source_gold']);self.assertFalse(r['full_original_drawing_identity_audit'])
  self.assertIn('not a twelve-original-drawing',r['drawing_review_scope']);self.assertEqual(r['represented_original_structure_spot_checks'],[])
if __name__=='__main__':unittest.main()
