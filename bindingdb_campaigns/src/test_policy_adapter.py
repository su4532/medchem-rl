import copy,json,unittest
from policy_adapter import compact,Episode,MeasuredPool,select_start,EvidenceChanged,CatalogEpisode,InvalidAction
from catalog_environments import source_holds
class AdapterObservationTests(unittest.TestCase):
 def pool(self):
  return MeasuredPool({'environment_id':'private_patent_id','metadata':{'target':'test target','endpoint':'Ki','source_url':'secret_source','source_type':'private','assay':'secret_assay','title':'secret_title'},'starts':['a'],
   'nodes':[{'id':'a','smiles':'CC','measurement':{'p_activity':None,'relation':'interval','p_activity_lower':4.,'p_activity_upper':6.,'p_activity_lower_strict':True,'p_activity_upper_strict':False,'source_records':[{'source_url':'secret_source','id':'secret_original'}]}},
            {'id':'b','smiles':'CCC','measurement':{'p_activity':7.,'relation':'=','p_activity_lower_strict':False,'p_activity_upper_strict':False,'source_records':[{'value':'secret_future'}]}}],
   'edges':[{'source':'a','target':'b','edit':{'type':'single_substitution','witnesses':[{'shared_core':'secret_witness','source_variable':'secret_fragment'}]}}]})
 def test_strict_interval_endpoints_preserved(self):
  o=compact(Episode(self.pool()).observation())['observed'][0]
  self.assertEqual((o['p_activity_lower'],o['p_activity_upper']),(4.,6.));self.assertIs(o['p_activity_lower_strict'],True);self.assertIs(o['p_activity_upper_strict'],False)
 def test_provenance_and_witnesses_removed(self):
  o=compact(Episode(self.pool()).observation());text=json.dumps(o)
  self.assertNotIn('secret_',text);self.assertNotIn('private_patent_id',text);self.assertNotIn('source_records',text);self.assertNotIn('witness',text)
  self.assertEqual(o['available_actions'][0]['observed_neighbors'],['a'])
 def test_unobserved_outcomes_do_not_change_public_observation(self):
  p=self.pool();before=compact(Episode(p).observation());p.nodes['b']['measurement']['p_activity']=123.
  self.assertEqual(before,compact(Episode(p).observation()))
 def test_acquisition_reveals_only_new_measurement(self):
  e=Episode(self.pool(),budget=1);result=e.step('b');o=compact(result['observation'])
  self.assertEqual(o['observed'][1]['p_activity'],7.);self.assertTrue(o['terminated']);self.assertEqual(o['available_actions'],[]);self.assertNotIn('secret_',json.dumps(o))
 def test_known_source_hold_applies_without_midpoint_heuristic(self):
  h=[{'patent':'US20250313563','exclude_from_reward_recommendation':True}]
  self.assertEqual(source_holds({'source_document_keys':['patent:US20250313563']},h),h)
  self.assertEqual(source_holds({'source_document_keys':['patent:US123']},h),[])
 def test_exact_reward_rejects_censored_start_or_no_exact_start(self):
  p=self.pool()
  with self.assertRaises(EvidenceChanged):select_start(p,0,'a',True)
  with self.assertRaises(EvidenceChanged):select_start(p,0,None,True)
 def test_default_start_is_seeded_from_declared_exact_starts(self):
  p=self.pool();p.starts=['a','b'];self.assertEqual(select_start(p,0,None,True),'b');self.assertEqual(select_start(p,0,'b',True),'b')
  self.assertIsNone(select_start(p,0,None,False));self.assertEqual(select_start(p,0,'a',False),'a')
 def test_exact_start_removes_low_high_reward_order_dependence(self):
  data={'environment_id':'order_check','metadata':{},'starts':['a'],'nodes':[{'id':i,'smiles':s,'measurement':{'p_activity':v,'relation':'='}} for i,s,v in [('a','CC',4.),('b','CCC',6.),('c','CCCC',7.)]],'edges':[{'source':'a','target':i,'edit':{'type':'single_substitution'}} for i in ['b','c']]}
  totals=[]
  for order in [('b','c'),('c','b')]:
   p=MeasuredPool(copy.deepcopy(data));e=Episode(p,budget=2,start_id=select_start(p,0,None,True));totals.append(sum(e.step(x)['reward'] for x in order))
  self.assertEqual(totals,[3.,3.])
 def test_invalid_actions_do_not_reveal_hidden_pool_membership(self):
  data={'environment_id':'membership_check','metadata':{},'starts':['a'],'nodes':[{'id':i,'smiles':s,'measurement':{'p_activity':v,'relation':'='}} for i,s,v in [('a','CC',4.),('b','CCC',6.),('c','CCCC',7.)]],'edges':[{'source':s,'target':t,'edit':{'type':'single_substitution'}} for s,t in [('a','b'),('b','c')]]}
  adapter=CatalogEpisode.__new__(CatalogEpisode);adapter._verify=lambda:None;adapter.episode=Episode(MeasuredPool(data),budget=2,start_id='a');before=adapter.episode.state();errors=[]
  for action in ['c','absent']:
   with self.assertRaises(InvalidAction) as error:adapter.step(action)
   errors.append(str(error.exception));self.assertEqual(adapter.episode.state(),before)
  self.assertEqual(errors,['Select a compound from available_actions']*2)
if __name__=='__main__':unittest.main()
