"""Pure small metadata fixtures, including the frozen helpers' actual shapes."""
import copy
import unittest

import catalog_candidate_qualification as q
import stage_candidate_retry as single
import stage_selected_candidate_retry as selected


class CandidateQualificationTests(unittest.TestCase):
    def setUp(self):
        self.failure={'stage':'fixed_core_decomposition','source_series':'unspecified','component':2,'core_smarts':'[#6]','detail':'timeout'}
        self.pins={'report_file':'report.json','files':{'report.json':{'sha256':'a'*64}},
            'candidate':{'node_count':40,'edge_count':478,'sorted_node_ids_sha256':'b'*64,'raw_edges_sha256':'c'*64,
                         'failure_index':0,'failure':self.failure},'failure_set':[self.failure]}
        self.publication={'schema':'candidate-additive-reconciliation/v1','original_report_sha256':'a'*64,
            'resolved':[{'failure':self.failure,'stage':'bindingdb_campaigns/staging/selected_candidate_retry/example','pins_sha256':'d'*64}],
            'original_failure_set':[self.failure],'remaining_failure_set':[],'canonical_admission':'pending_postcommit_canonical_audits'}
        self.report={'pool_id':'pool','candidate_publication':self.publication}

    def metadata(self,helper=single):
        return {'source_pool_id':'pool','series_audit':{'matching_strategy':'Greedy','candidate_only_retry':helper.evidence(self.pins,'d'*64)}}

    def test_default_legacy_exact_values_and_field_set_unchanged(self):
        self.assertEqual(q.alignment_qualification({},{}),{'alignment_strategy':'GreedyChunks','alignment_strategy_explicit':False,
            'alignment_recovery_used':False,'alignment_qualification':q.DEFAULT})

    def test_full_recovery_legacy_exact_values_and_field_set_unchanged(self):
        m={'series_audit':{'matching_strategy':'Greedy','alignment_recovery':{'verification_status':'passed'}}}
        self.assertEqual(q.alignment_qualification(m,{}),{'alignment_strategy':'Greedy','alignment_strategy_explicit':True,
            'alignment_recovery_used':True,'alignment_qualification':q.FULL})

    def test_single_actual_helper_shape_is_candidate_origin(self):
        out=q.alignment_qualification(self.metadata(),self.report)
        self.assertTrue(out['candidate_only_retry_used']);self.assertTrue(out['alignment_recovery_used'])
        self.assertTrue(out['candidate_publication_link_matches_metadata']);self.assertEqual(out['candidate_graph_origin'],'candidate_retry')
        self.assertEqual(out['candidate_retry_historical_stage_status'],'staged_unreviewed')
        self.assertIn('non-exhaustive',out['alignment_qualification'])

    def test_selected_actual_helper_shape_is_candidate_origin(self):
        out=q.alignment_qualification(self.metadata(selected),self.report)
        self.assertTrue(out['candidate_publication_link_matches_metadata']);self.assertEqual(out['candidate_retry_method'],selected.METHOD)

    def test_retained_default_graph_not_labeled_candidate_retry(self):
        out=q.alignment_qualification({'source_pool_id':'pool'},self.report)
        self.assertFalse(out['candidate_only_retry_used']);self.assertFalse(out['alignment_recovery_used'])
        self.assertEqual(out['candidate_graph_origin'],'retained_prior_graph');self.assertEqual(out['alignment_strategy'],'GreedyChunks')

    def test_retained_full_recovery_graph_preserves_its_own_strategy(self):
        m={'source_pool_id':'pool','series_audit':{'matching_strategy':'Greedy','alignment_recovery':{'verification_status':'passed'}}}
        out=q.alignment_qualification(m,self.report)
        self.assertTrue(out['alignment_recovery_used']);self.assertTrue(out['full_pool_alignment_recovery_used'])
        self.assertFalse(out['candidate_only_retry_used']);self.assertEqual(out['candidate_graph_origin'],'retained_prior_graph')
        self.assertTrue(out['alignment_qualification'].startswith(q.FULL))

    def test_staging_metadata_does_not_claim_publication(self):
        out=q.alignment_qualification(self.metadata(),{})
        self.assertTrue(out['candidate_only_retry_used']);self.assertFalse(out['candidate_pool_publication_recorded'])
        self.assertFalse(out['candidate_publication_link_matches_metadata']);self.assertIn('not established',out['candidate_metadata_notice'])

    def test_other_pool_does_not_label_old_graph_as_retained(self):
        out=q.alignment_qualification({'source_pool_id':'other'},self.report)
        self.assertFalse(out['candidate_pool_publication_recorded']);self.assertNotEqual(out['candidate_graph_origin'],'retained_prior_graph')

    def test_pin_and_original_report_mismatches_are_explicit(self):
        for key in ['pins_sha256','prior_report_sha256']:
            with self.subTest(key=key):
                m=self.metadata();m['series_audit']['candidate_only_retry'][key]='e'*64
                out=q.alignment_qualification(m,self.report)
                self.assertTrue(out['candidate_only_retry_used']);self.assertFalse(out['candidate_publication_link_matches_metadata'])

    def test_selected_failure_mismatch_is_not_reported_as_matching(self):
        m=self.metadata(selected);m['series_audit']['candidate_only_retry']['selected_failure']['component']=4
        self.assertFalse(q.alignment_qualification(m,self.report)['candidate_publication_link_matches_metadata'])

    def test_duplicate_publication_pin_is_ambiguous(self):
        report=copy.deepcopy(self.report);report['candidate_publication']['resolved']*=2
        self.assertFalse(q.alignment_qualification(self.metadata(),report)['candidate_publication_link_matches_metadata'])

    def test_unknown_candidate_shapes_are_visible_without_claimed_use(self):
        for value in [{},'unknown',{'method':'unreviewed'}]:
            with self.subTest(value=value):
                out=q.alignment_qualification({'series_audit':{'candidate_only_retry':value}},self.report)
                self.assertTrue(out['candidate_only_retry_metadata_present']);self.assertFalse(out['candidate_only_retry_used'])
                self.assertEqual(out['candidate_graph_origin'],'unrecognized_candidate_metadata')

    def test_wrong_strategy_or_timeout_is_unrecognized(self):
        for key,value in [('matching_strategy','GreedyChunks'),('rdkit_timeout_seconds',180),('publication_status','approved')]:
            m=self.metadata();m['series_audit']['candidate_only_retry'][key]=value
            self.assertFalse(q.alignment_qualification(m,self.report)['candidate_only_retry_recognized'])

    def test_qualification_is_pure_and_has_no_admission_or_fitness_fields(self):
        m=self.metadata(selected);report=copy.deepcopy(self.report);before=copy.deepcopy((m,report))
        out=q.alignment_qualification(m,report)
        self.assertEqual((m,report),before)
        self.assertFalse({'fitness_flags','potential_sequential_training','source_gold','accepted','chronology','canonical_admission'} & set(out))
        self.assertIn('does not establish',out['alignment_qualification'])


if __name__=='__main__':unittest.main()
