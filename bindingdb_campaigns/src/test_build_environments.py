import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build_environments as builder


def record(value=10, relation='=', source_id='compound-1', **fields):
    return dict(id='record-1', smiles='CCO', source_compound_id=source_id,
                value=value, unit='nM', relation=relation, exact=relation == '=',
                p_activity=9-math.log10(value) if relation == '=' else None,
                endpoint='IC50', **fields)


class MeasurementTests(unittest.TestCase):
    def test_strict_bounds_conflict_at_equality(self):
        self.assertEqual(builder.reconcile([record(), record(relation='>')])[1],
                         'replicate_conflicts_with_censoring_bound')
        self.assertIsNone(builder.reconcile([record(), record(relation='>=')])[1])

    def test_empty_strict_interval(self):
        self.assertEqual(builder.reconcile([record(relation='<'), record(relation='>')])[1],
                         'contradictory_censoring_bounds')
        self.assertIsNone(builder.reconcile([record(relation='<='), record(relation='>=')])[1])

    def test_identity_and_replicate_conflicts(self):
        self.assertEqual(builder.reconcile([record(), record(source_id='compound-2')])[1],
                         'multiple_source_compound_ids_for_one_structure')
        self.assertEqual(builder.reconcile([record(), record(value=1000)])[1],
                         'replicate_disagreement_over_1_log10')

    def test_censor_retains_direction_without_point_reward(self):
        measurement, error = builder.reconcile([record(relation='>')])
        self.assertIsNone(error)
        self.assertIsNone(measurement['p_activity'])
        self.assertTrue(measurement['p_activity_upper_strict'])
        self.assertEqual(measurement['source_records'][0]['relation'], '>')

    def build(self, records, metadata=None):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'graphs').mkdir()
            path=root/'pool.json'
            path.write_text(json.dumps(dict(pool_id='test',source='test',metadata=metadata or {},records=records)))
            with patch.object(builder,'ROOT',root):
                return builder.process(str(path))

    def test_duplicate_row_ids_cannot_overwrite_oracle(self):
        result=self.build([record(), dict(record(),smiles='CCC',value=100)])
        self.assertFalse(result['environments'])
        self.assertEqual(result['exclusions'][0]['reason'],'duplicate_input_record_ids_require_source_repair')

    def test_missing_assay_is_quarantined(self):
        result=self.build([record()],{'qualification':'provisional_missing_assay_identity'})
        self.assertFalse(result['environments'])
        self.assertEqual(result['exclusions'][0]['detail'],'missing_explicit_assay_identity')

    def test_ambiguous_source_structure_is_quarantined(self):
        result=self.build([record(structure_qualification='racemate represented as one stereoisomer')])
        self.assertFalse(result['environments'])
        self.assertEqual(result['exclusions'][0]['reason'],'source_qualification_quarantine')

    def test_mixture_cannot_be_assigned_to_one_enantiomer(self):
        mixed=dict(record(),smiles='C[C@H](O)c1ccccc1.C[C@@H](O)c1ccccc1')
        result=self.build([mixed])
        self.assertFalse(result['environments'])
        self.assertTrue(any(e['reason']=='ambiguous_equal_size_parent_fragments' for e in result['exclusions']))

    def test_computational_failure_is_retryable(self):
        with patch.object(builder,'build_graph',side_effect=RuntimeError('simulated computation failure')):
            result=self.build([record()])
        self.assertEqual(result['status'],'needs_retry')
        self.assertEqual(result['computational_failures'][0]['stage'],'graph_construction')

    def test_mixture_quarantine_preserves_independently_measured_enantiomer(self):
        mixed=dict(record(),smiles='C[C@H](O)c1ccccc1.C[C@@H](O)c1ccccc1')
        pure=dict(record(source_id='pure'),id='pure-row',smiles='C[C@H](O)c1ccccc1')
        result=self.build([mixed,pure])
        self.assertEqual(result['normalization'][0]['valid_measured_nodes'],1)
        self.assertEqual(result['exclusions'][0]['source_ids'],['record-1'])

    def test_fallback_proposals_do_not_claim_coverage_before_success(self):
        graph={'edges':[{'source':'a','target':'b','edit':{'witnesses':[
            {'shared_core':'[1*]CCOc1ccccc1'}, {'shared_core':'[1*]C1CCCCC1'}]}}]}
        self.assertEqual(len(builder.fallback_cores(graph)),2)


if __name__=='__main__':
    unittest.main()
