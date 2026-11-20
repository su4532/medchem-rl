"""Copied-real-artifact consumer checks; no graph build or production admission.

The temporary fixture narrows the existing report to one environment and repins
that copied report in a copied supplement/approval. All environment, source,
baseline, method, review, control and archive bytes remain exact copies. The
inspector uses a minimal temporary rendering stub: these tests exercise evidence
gating and qualification text, not drawing/layout quality.
"""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import audit_evidence
from audit_evidence import sha, VERSION
from catalog_environments import ROOT, catalog
import inspect_catalog
from policy_adapter import current_entry, EvidenceChanged

EID = 'bindingdb_patents_854df974ae5bd0e5__61350fcdf01f'
PID = 'bindingdb_patents_854df974ae5bd0e5'
APPROVAL = 'reports/measurement_precision_composite_approval.json'
SUPPLEMENT = 'audits/chemistry/measurement_precision/' + EID + '.measurement-precision.json'
CRITERIA = {'min_nodes': 50, 'min_exact_nodes': 20, 'min_exact_fraction': .5,
            'min_diameter': 4, 'min_pactivity_range': 1.}


class CopiedRealConsumerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'bindingdb_campaigns'
        self.live_hashes = {}
        approval = json.loads((ROOT / APPROVAL).read_bytes())
        supplement = json.loads((ROOT / SUPPLEMENT).read_bytes())
        paths = {APPROVAL, SUPPLEMENT, 'src/build_environments.py', 'src/audit_evidence.py',
                 'audits/chemistry/audit_release_integrity.py',
                 supplement['environment'], supplement['input_file'], supplement['build_report'],
                 supplement['baseline_audit'], *supplement['archives'].values()}
        paths.update(approval[key]['file'] for key in
                     ['method_script', 'canonical_validator', 'runtime', 'independent_review'])
        paths.update(item['file'] for item in approval['controls'])
        for relative in paths:
            source, target = ROOT / relative, self.root / relative
            raw = source.read_bytes(); self.live_hashes[source] = sha(raw)
            target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(raw)
        self.addCleanup(self.assert_live_unchanged)
        report_path = self.root / supplement['build_report']
        report = json.loads(report_path.read_bytes())
        report['environments'] = [e for e in report['environments'] if e['environment_id'] == EID]
        self.assertEqual(len(report['environments']), 1)
        self.write(report_path, report)
        supplement['build_report_sha256'] = sha(report_path.read_bytes())
        self.write(self.root / SUPPLEMENT, supplement)
        approval['approved_reports'] = [{'environment_id': EID, 'file': SUPPLEMENT,
                                        'sha256': sha((self.root / SUPPLEMENT).read_bytes())}]
        approval['status'] = 'approved_for_explicit_reports'
        self.write(self.root / APPROVAL, approval)
        self.approval_pin = {'file': APPROVAL, 'sha256': sha((self.root / APPROVAL).read_bytes())}
        patch = mock.patch.object(audit_evidence, 'APPROVAL_MANIFEST', self.approval_pin)
        patch.start(); self.addCleanup(patch.stop)
        provenance = json.loads((ROOT / 'reports/provenance_groups.json').read_bytes())
        gid = provenance['pool_id_to_group'][PID]
        self.write(self.root / 'reports/provenance_groups.json', {
            'pool_id_to_group': {PID: gid},
            'groups': [g for g in provenance['groups'] if g['group_id'] == gid]})
        # Explicitly stub only expensive drawing; the real inspector main/gates run.
        (self.root.parent / 'pilot/inspect_environments.py').write_text(
            'import json\n'
            'def load_environment(path): return json.loads(path.read_text())\n'
            'TEMPLATE = "__DATA__"\n')
        # The subprocess closure imports a copied resolver with this fixture pin.
        resolver_path = self.root / 'src/audit_evidence.py'
        production_hash = sha((ROOT / APPROVAL).read_bytes())
        resolver_path.write_text(resolver_path.read_text().replace(production_hash, self.approval_pin['sha256']))
        self.baseline_path = self.root / supplement['baseline_audit']
        self.baseline_before = self.baseline_path.read_bytes()

    @staticmethod
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def assert_live_unchanged(self):
        for path, digest in self.live_hashes.items():
            self.assertEqual(sha(path.read_bytes()), digest, str(path))

    def build_catalog(self):
        return catalog(self.root, VERSION, CRITERIA)

    def run_inspector(self):
        args = ['inspect_catalog.py', '--root', str(self.root), '--limit', '1', '--include', EID]
        with mock.patch.object(sys, 'argv', args), contextlib.redirect_stdout(io.StringIO()):
            inspect_catalog.main()
        return json.loads((self.root / 'reports/curator_inspector_selection.json').read_bytes())

    def run_closure(self):
        script = self.root / 'audits/chemistry/audit_release_integrity.py'
        result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=30)
        self.assertIn(result.returncode, [0, 1], result.stderr)
        return result.returncode, json.loads(script.with_suffix('.json').read_bytes())

    def test_actual_612_node_evidence_flows_through_all_consumers(self):
        status = self.build_catalog()
        self.assertEqual(status['valid_audited_environments'], 1)
        row, _ = current_entry(self.root, EID, require_sequential=False)
        self.assertEqual(row['nodes'], 612)
        self.assertEqual(row['audit_resolution']['effective_measurements']['counts']['nodes_checked'], 612)
        self.assertEqual(row['exact_nodes'], 572)
        self.assertFalse(row['baseline_audit_passed'])
        self.assertEqual(len(row['original_measurement_errors']), 1)
        self.assertEqual(row['audit_resolution']['supplement_admission_status'], 'pending_review_no_catalog_admission')
        inspector = self.run_inspector()
        self.assertEqual(len(inspector['selected']), 1)
        self.assertEqual(inspector['skipped_after_catalog_changed'], [])
        payload = json.loads((self.root / 'inspect_curated_selection.html').read_bytes())
        metadata = payload['environments'][0]['metadata']
        self.assertIn('original baseline remains failed', metadata['catalog_display']['audit_evidence'])
        self.assertIn('source exact replicates disagree', metadata['catalog_display']['original_measurement_errors'])
        code, closure = self.run_closure()
        self.assertEqual(code, 0, closure['issues'])
        self.assertTrue(closure['passed'])
        self.assertEqual(closure['stats']['composite_admissions_original_baseline_still_failed'], 1)
        self.assertEqual(closure['stats']['attached_records_compared'], 696)
        self.assertEqual(self.baseline_before, self.baseline_path.read_bytes())

    def test_stale_method_is_rejected_by_each_consumer(self):
        self.build_catalog()
        path = self.root / 'audits/chemistry/measurement_precision_supplement.py'
        path.write_bytes(path.read_bytes() + b'\n# stale fixture\n')
        with self.assertRaises(EvidenceChanged):
            current_entry(self.root, EID, require_sequential=False)
        inspector = self.run_inspector()
        self.assertEqual(inspector['selected'], [])
        self.assertEqual(len(inspector['skipped_after_catalog_changed']), 1)
        code, closure = self.run_closure()
        self.assertEqual(code, 1)
        self.assertEqual(closure['stats']['issue.independent_audit_failed'], 1)
        self.assertEqual(self.build_catalog()['valid_audited_environments'], 0)

    def test_pending_external_approval_keeps_real_case_out(self):
        path = self.root / APPROVAL
        value = json.loads(path.read_bytes())
        value['status'] = 'method_approved_pending_integration_review'
        self.write(path, value)
        with mock.patch.object(audit_evidence, 'APPROVAL_MANIFEST', {
                'file': APPROVAL, 'sha256': sha(path.read_bytes())}):
            self.assertEqual(self.build_catalog()['valid_audited_environments'], 0)
        self.assertEqual(self.baseline_before, self.baseline_path.read_bytes())


if __name__ == '__main__':
    unittest.main()
