"""Small synthetic artifact fixtures; no producer imports or graph execution."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import audit_evidence
from audit_evidence import AuditEvidenceError, resolve_audit, sha, TENFOLD_ERROR, VERSION


class AuditEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'bindingdb_campaigns'
        patch = mock.patch.object(audit_evidence, 'APPROVAL_MANIFEST', None); patch.start(); self.addCleanup(patch.stop)
        self.paths = {'environment_file': 'environments/e.json', 'pool_file': 'data/pools/p.json',
                      'report_file': 'reports/pool_builds/p.json', 'audit_file': 'audits/chemistry/full/e.validation.json'}
        self.put('src/validate_environments.py', '# canonical stub\n', raw=True)
        self.put('../pilot/medchem_env/runtime.py', '# frozen stub', raw=True)
        runtime_patch=mock.patch.object(audit_evidence,'FROZEN_RUNTIME_SHA',self.hash('../pilot/medchem_env/runtime.py'));runtime_patch.start();self.addCleanup(runtime_patch.stop)
        self.pool = {'pool_id': 'p', 'records': [{'id': 'r1'}]}
        self.put(self.paths['pool_file'], self.pool)
        self.env = {'environment_id': 'e', 'metadata': {'source_pool_id': 'p', 'builder_version': VERSION},
                    'nodes': [{'id': 'n1'}], 'edges': []}
        self.put(self.paths['environment_file'], self.env)
        self.report = {'pool_id': 'p', 'input_file': self.paths['pool_file'],
                       'input_sha256': self.hash(self.paths['pool_file']), 'status': 'complete',
                       'computational_failures': [], 'builder_version': VERSION,
                       'environments': [{'environment_id': 'e', 'file': self.paths['environment_file'], 'nodes': 1, 'edges': 0}]}
        self.put(self.paths['report_file'], self.report)
        section = {'passed': True, 'counts': {'nodes_checked': 1}, 'errors': [], 'warnings': []}
        self.audit = {'environment_id': 'e', 'sha256': self.hash(self.paths['environment_file']),
                      'validator_sha256': self.hash('src/validate_environments.py'), 'passed': True,
                      **{key: copy.deepcopy(section) for key in ['chemistry', 'runtime', 'measurements']}}
        self.put(self.paths['audit_file'], self.audit)

    def put(self, name, value, raw=False):
        path = self.root / name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if raw else json.dumps(value))

    def hash(self, name):
        return sha((self.root / name).read_bytes())

    def resolve(self, **kwargs):
        return resolve_audit(self.root, **self.paths, **kwargs)

    def test_current_canonical_evidence_passes(self):
        result = self.resolve()
        self.assertTrue(result['accepted']); self.assertEqual(result['mode'], 'canonical')
        self.assertTrue(result['baseline_passed']); self.assertEqual(len(result['evidence']), 6)
        self.assertEqual(self.resolve(expected=result), result)

    def test_known_floating_failure_remains_disabled_pending_review(self):
        self.audit['passed'] = False
        self.audit['measurements'].update(passed=False, errors=[{'node': 'n1', 'error': TENFOLD_ERROR}])
        self.put(self.paths['audit_file'], self.audit)
        with self.assertRaisesRegex(AuditEvidenceError, '[Nn]o reviewed supplemental admission'):
            self.resolve()

    def test_other_measurement_failure_rejected(self):
        self.audit['measurements']['errors'] = [{'error': 'different defect'}]
        self.put(self.paths['audit_file'], self.audit)
        with self.assertRaises(AuditEvidenceError): self.resolve()

    def test_top_level_pass_cannot_mask_failed_chemistry_or_runtime(self):
        for key in ('chemistry', 'runtime'):
            with self.subTest(key=key):
                bad = copy.deepcopy(self.audit); bad[key]['passed'] = False
                self.put(self.paths['audit_file'], bad)
                with self.assertRaisesRegex(AuditEvidenceError, 'chemistry or runtime'): self.resolve()

    def test_stale_source_and_validator_fail(self):
        self.put(self.paths['pool_file'], {**self.pool, 'changed': True})
        with self.assertRaisesRegex(AuditEvidenceError, 'source pool'): self.resolve()
        self.put(self.paths['pool_file'], self.pool)
        self.put('src/validate_environments.py', '# changed', raw=True)
        with self.assertRaisesRegex(AuditEvidenceError, 'canonical-validator'): self.resolve()

    def test_stale_environment_or_baseline_identity_fails(self):
        self.env['nodes'].append({'id': 'n2'}); self.put(self.paths['environment_file'], self.env)
        with self.assertRaises(AuditEvidenceError): self.resolve()
        self.env['nodes'].pop(); self.put(self.paths['environment_file'], self.env)
        self.audit['environment_id'] = 'other'; self.put(self.paths['audit_file'], self.audit)
        with self.assertRaisesRegex(AuditEvidenceError, 'identities'): self.resolve()

    def test_current_report_must_be_complete_and_list_environment(self):
        for change in ({'status': 'needs_retry'}, {'computational_failures': [{'stage': 'fixed_core_decomposition'}]}, {'environments': []}):
            with self.subTest(change=change):
                self.put(self.paths['report_file'], {**self.report, **change})
                with self.assertRaises(AuditEvidenceError): self.resolve()

    def test_snapshot_checks_all_evidence_bytes(self):
        expected = self.resolve()
        self.audit['runtime']['scope'] = 'changed metadata'
        self.put(self.paths['audit_file'], self.audit)
        with self.assertRaisesRegex(AuditEvidenceError, 'snapshot'): self.resolve(expected=expected)

    def test_no_path_escape(self):
        paths = {**self.paths, 'pool_file': '../escape.json'}
        with self.assertRaises(AuditEvidenceError): resolve_audit(self.root, **paths)

    def test_original_failed_audit_bytes_never_modified(self):
        self.audit['passed'] = False; self.audit['measurements'].update(passed=False, errors=[{'error': TENFOLD_ERROR}])
        self.put(self.paths['audit_file'], self.audit); before = (self.root / self.paths['audit_file']).read_bytes()
        with self.assertRaises(AuditEvidenceError): self.resolve()
        self.assertEqual(before, (self.root / self.paths['audit_file']).read_bytes())


class CompositeEvidenceTests(unittest.TestCase):
    put = AuditEvidenceTests.put
    hash = AuditEvidenceTests.hash
    resolve = AuditEvidenceTests.resolve
    def setUp(self):
        AuditEvidenceTests.setUp(self)
        records = [{'id': 'r1', 'value': 6.31, 'unit': 'nM', 'relation': '='},
                   {'id': 'r2', 'value': 63.1, 'unit': 'nM', 'relation': '='}]
        self.pool['records'] = records; self.put(self.paths['pool_file'], self.pool)
        self.env['nodes'][0].update(source_ids=['r1', 'r2'], measurement={'source_records': records})
        self.put(self.paths['environment_file'], self.env)
        self.report['input_sha256'] = self.hash(self.paths['pool_file']); self.put(self.paths['report_file'], self.report)
        self.audit.update(passed=False, sha256=self.hash(self.paths['environment_file']))
        self.audit['measurements'].update(passed=False, errors=[{'node': 'n1', 'error': TENFOLD_ERROR}], counts={'nodes_checked': 0})
        self.audit['chemistry']['counts'] = {'nodes_checked': 1, 'edges_checked': 0, 'original_source_structure_checks': 2}
        self.audit['runtime']['counts'] = {'observations_checked': 1, 'successful_steps': 0, 'public_edge_directions_checked': 0}
        self.put(self.paths['audit_file'], self.audit)
        self.script = 'audits/chemistry/measurement_precision_supplement.py'; self.put(self.script, '# reviewed stub', raw=True)
        self.put('../pilot/medchem_env/runtime.py', '# frozen stub', raw=True)
        original, derived = 'original measurement function', 'derived measurement function'
        self.put('archives/original.txt', original, raw=True); self.put('archives/derived.txt', derived, raw=True)
        self.put('archives/audit.json', self.audit)
        self.put('archives/validator.py', (self.root / 'src/validate_environments.py').read_text(), raw=True)
        self.supplement_path = 'audits/chemistry/measurement_precision/e.measurement-precision.json'
        self.supplement = {'schema_version': 'exact-tenfold-measurement-supplement/v1', 'environment_id': 'e',
            'environment': self.paths['environment_file'], 'environment_sha256': self.hash(self.paths['environment_file']),
            'baseline_audit': self.paths['audit_file'], 'baseline_audit_sha256': self.hash(self.paths['audit_file']),
            'baseline_validator_sha256': self.hash('src/validate_environments.py'), 'runtime_sha256': self.hash('../pilot/medchem_env/runtime.py'),
            'supplement_path': self.script, 'supplement_sha256': self.hash(self.script),
            'build_report': self.paths['report_file'], 'build_report_sha256': self.hash(self.paths['report_file']),
            'input_file': self.paths['pool_file'], 'input_sha256': self.hash(self.paths['pool_file']),
            'baseline_overall_passed': False, 'baseline_measurement_errors': self.audit['measurements']['errors'],
            'baseline_chemistry_passed': True, 'baseline_runtime_passed': True,
            'required_baseline_coverage_counts': {s: self.audit[s]['counts'] for s in ['chemistry', 'runtime']},
            'embedded_rows_equal_current_input': 2, 'measurements': {'passed': True, 'errors': [], 'warnings': [],
                'counts': {'nodes_checked': 1, 'raw_records_checked': 2, 'exact_nodes': 1, 'censored_nodes': 0}},
            'artifacts_unchanged_through_check': True, 'passed': True, 'admission_status': 'pending_review_no_catalog_admission',
            'resolved_baseline_errors': [{'node_id': 'n1', 'original_error': TENFOLD_ERROR,
                'minimum_concentration_M': '631/100000000000', 'maximum_concentration_M': '631/10000000000',
                'ratio_numerator': 10, 'ratio_denominator': 1, 'exact_predicate_result': False,
                'legacy_float_spread': 1.0000000000000009, 'exact_source_record_ids': ['r1', 'r2']}],
            'derivation': {'old_predicate': 'if spread > 1:', 'new_predicate': 'if _exact_replicates_exceed_tenfold(records):',
                'source_replacement_count': 1, 'restored_AST_equals_original': True,
                'original_function_sha256': self.hash('archives/original.txt'), 'derived_function_sha256': self.hash('archives/derived.txt')},
            'archives': {'baseline_failed_audit': 'archives/audit.json', 'baseline_validator': 'archives/validator.py',
                'original_measurement_function': 'archives/original.txt', 'derived_measurement_function': 'archives/derived.txt'}}
        self.review_path = 'reviews/independent.json'
        self.review = {'verdict': 'PASS', 'production_files_unchanged': True,
            'supplement_sha256': self.hash(self.script), 'canonical_validator_sha256': self.hash('src/validate_environments.py'),
            'runtime_sha256': self.hash('../pilot/medchem_env/runtime.py'),
            'environment_sha256': self.hash(self.paths['environment_file']), 'baseline_audit_sha256': self.hash(self.paths['audit_file'])}
        self.put(self.review_path, self.review)
        self.put('reviews/controls.json', {'passed': True, 'live_files_unchanged': True, 'supplement_sha256': self.hash(self.script)})
        self.approval_path = 'reports/approval.json'
        self.approval = {'schema_version': 'measurement-precision-composite-approval/v1', 'status': 'approved_for_explicit_reports',
            'method_id': self.supplement['schema_version'], 'method_script': self.pin(self.script),
            'canonical_validator': self.pin('src/validate_environments.py'), 'runtime': self.pin('../pilot/medchem_env/runtime.py'),
            'independent_review': self.pin(self.review_path), 'controls': [self.pin('reviews/controls.json')]}
        self.approve()

    def pin(self, path):
        return {'file': path, 'sha256': self.hash(path)}

    def approve(self):
        self.put(self.supplement_path, self.supplement)
        self.approval['approved_reports'] = [{'environment_id': 'e', **self.pin(self.supplement_path)}]
        self.save_approval()

    def save_approval(self):
        self.put(self.approval_path, self.approval)
        audit_evidence.APPROVAL_MANIFEST = self.pin(self.approval_path)

    def test_composite_preserves_original_failure_and_pending_status(self):
        before = (self.root / self.paths['audit_file']).read_bytes()
        result = self.resolve()
        self.assertTrue(result['accepted']); self.assertFalse(result['baseline_passed'])
        self.assertEqual(result['mode'], 'canonical_chemistry_runtime_plus_reviewed_measurements')
        self.assertEqual(result['original_measurement_errors'], self.audit['measurements']['errors'])
        self.assertEqual(result['effective_measurements']['counts']['nodes_checked'], 1)
        self.assertEqual(result['supplement_admission_status'], 'pending_review_no_catalog_admission')
        self.assertEqual(before, (self.root / self.paths['audit_file']).read_bytes())
        self.assertEqual(result, self.resolve(expected=result))

    def test_integration_pending_or_unlisted_report_fails(self):
        self.approval['status'] = 'method_approved_pending_integration_review'; self.save_approval()
        with self.assertRaisesRegex(AuditEvidenceError, 'approval pending'): self.resolve()
        self.approval['status'] = 'approved_for_explicit_reports'; self.approval['approved_reports'] = []; self.save_approval()
        with self.assertRaisesRegex(AuditEvidenceError, 'not explicitly allowlisted'): self.resolve()

    def test_report_review_script_runtime_or_approval_drift_fails(self):
        for path in [self.supplement_path, self.review_path, self.script, '../pilot/medchem_env/runtime.py', self.approval_path]:
            with self.subTest(path=path):
                original = (self.root / path).read_bytes(); (self.root / path).write_bytes(original+b' ')
                with self.assertRaises(AuditEvidenceError): self.resolve()
                (self.root / path).write_bytes(original)

    def test_full_measurement_coverage_and_clean_section_required(self):
        for section in [{'passed': False, 'errors': []}, {'passed': True, 'errors': [{'error': 'other'}]},
                        {'counts': {'nodes_checked': 0, 'raw_records_checked': 2, 'exact_nodes': 1, 'censored_nodes': 0}}]:
            with self.subTest(section=section):
                old = copy.deepcopy(self.supplement['measurements']); self.supplement['measurements'].update(section); self.approve()
                with self.assertRaises(AuditEvidenceError): self.resolve()
                self.supplement['measurements'] = old
        self.approve()

    def test_extra_original_failure_cannot_be_waived(self):
        self.audit['measurements']['errors'].append({'node': 'n1', 'error': 'different error'})
        self.put(self.paths['audit_file'], self.audit); self.put('archives/audit.json', self.audit)
        self.review['baseline_audit_sha256'] = self.hash(self.paths['audit_file']); self.put(self.review_path, self.review)
        self.approval['independent_review'] = self.pin(self.review_path)
        self.supplement['baseline_audit_sha256'] = self.hash(self.paths['audit_file']); self.approve()
        with self.assertRaisesRegex(AuditEvidenceError, 'outside the approved boundary'): self.resolve()

    def test_each_failed_node_requires_exact_boundary_and_source_ids(self):
        for change in [{'ratio_numerator': 11}, {'exact_predicate_result': True}, {'legacy_float_spread': 1.0},
                       {'exact_source_record_ids': ['other']}, {'node_id': 'other'}]:
            with self.subTest(change=change):
                original = copy.deepcopy(self.supplement['resolved_baseline_errors'])
                self.supplement['resolved_baseline_errors'][0].update(change); self.approve()
                with self.assertRaises(AuditEvidenceError): self.resolve()
                self.supplement['resolved_baseline_errors'] = original
        self.approve()

    def test_archived_baseline_or_derivation_mismatch_fails(self):
        self.put('archives/audit.json', {})
        with self.assertRaisesRegex(AuditEvidenceError, 'archive_baseline_failed_audit'): self.resolve()
        self.put('archives/audit.json', self.audit)
        self.supplement['derivation']['source_replacement_count'] = 2; self.approve()
        with self.assertRaisesRegex(AuditEvidenceError, 'one reviewed predicate'): self.resolve()


if __name__ == '__main__': unittest.main()
