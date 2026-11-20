"""Bounded metadata tests; no catalog generation, molecular computation or runtime audit."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import catalog_qualifications as q

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / q.RECOVERED
PRIOR = ROOT / 'reports/provenance_history/catalog_qualifications__1923018fe7c052aaaf3188b638a4da9e3d90dbbfc0ae4a81db430f727f6e4665.py'


def read(path):
    return json.loads(path.read_text())


class P2X3DrawingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # One selected source and environment, not a corpus scan. All subsequent
        # mismatch tests use small copied dictionaries or temporary files.
        cls.audit = read(REC / 'P2X3-record-dispositions.json')
        cls.spot = read(REC / 'P2X3-largest-original-drawing-spotcheck.json')
        cls.review = read(REC / 'P2X3-largest-root-visual-review.json')
        cls.pool = read(ROOT / ('data/curated_pools/' + q.P2X3_POOL + '.json'))
        cls.env = read(ROOT / ('environments/' + q.P2X3_ENV + '.json'))
        cls.reconciliation = read(REC / 'US9718790-reconciliation.json')
        cls.documents, cls.files = q.load_source_validation(ROOT)
        cls.evidence = cls.documents['US9718790']
        cls.source_hash = cls.evidence['verified_inputs'][q.P2X3_POOL]

    def setUp(self):
        chosen = {r['rsid'] for r in self.audit['structure_spot_checks']} | {r['rsid'] for r in self.spot['records']}
        self.a = {'structure_spot_checks': copy.deepcopy(self.audit['structure_spot_checks'])}
        self.s = copy.deepcopy(self.spot); self.r = copy.deepcopy(self.review)
        self.p = {**copy.deepcopy({k: v for k, v in self.pool.items() if k != 'records'}),
                  'records': [copy.deepcopy(r) for r in self.pool['records'] if r['bindingdb_reactant_set_id'] in chosen]}
        nodes = {r['node_id'] for r in self.s['records']}
        self.e = {'environment_id': self.env['environment_id'], 'metadata': copy.deepcopy(self.env['metadata']),
                  'nodes': [copy.deepcopy(n) for n in self.env['nodes'] if n['id'] in nodes], 'edges': []}
        self.s['environment_nodes'] = len(self.e['nodes']); self.s['environment_edges'] = 0
        self.rows = {r['rsid']: copy.deepcopy(r) for r in self.reconciliation['records'] if r['rsid'] in chosen and r['assay_key'] == '398_1'}
        self.retained = chosen

    def merge(self):
        return q._p2x3_merge_checks(self.a, self.rows, self.retained, self.s, self.r, self.p, self.e)

    def qualification(self, embedded, digest=None, assay='398_1'):
        return q.source_validation({'document': 'US9718790', 'assay_key': assay}, {}, embedded, self.documents,
                                   pool_id=q.P2X3_POOL, pool_sha256=self.source_hash if digest is None else digest)

    def test_valid_six_distinct_source_checks_not_nine_review_occurrences(self):
        checks, expected = self.merge()
        self.assertEqual(len(checks), 6); self.assertEqual(len({r['rsid'] for r in checks}), 6)
        self.assertEqual(len(expected), 3)
        self.assertEqual(checks[:3], self.audit['structure_spot_checks'])

    def test_root_node_identity_mismatch(self):
        self.r['observations'][0]['node_id'] = 'incorrect'
        with self.assertRaisesRegex(ValueError, 'receipts disagree'): self.merge()

    def test_root_value_mismatch(self):
        self.r['observations'][0]['current_value_nM'] = 897
        with self.assertRaisesRegex(ValueError, 'value/unit mismatch'): self.merge()

    def test_current_source_identity_mismatch(self):
        rsid = self.s['records'][0]['rsid']
        next(r for r in self.p['records'] if r['bindingdb_reactant_set_id'] == rsid)['smiles'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'source record identity'): self.merge()

    def test_node_rsid_association_mismatch(self):
        node = next(n for n in self.e['nodes'] if n['id'] == self.s['records'][0]['node_id'])
        node['measurement']['source_records'] = []
        with self.assertRaisesRegex(ValueError, 'node/RSID/structure'): self.merge()

    def test_rat_assay_not_treated_as_human(self):
        self.p['metadata']['assay_key'] = '398_2'
        with self.assertRaisesRegex(ValueError, 'document or assay'): self.merge()

    def test_held_or_unmapped_selected_record_rejected(self):
        self.retained.remove(self.s['records'][0]['rsid'])
        with self.assertRaisesRegex(ValueError, 'held or unmapped'): self.merge()

    def test_duplicate_spot_record_rejected(self):
        self.s['records'].append(copy.deepcopy(self.s['records'][0]))
        with self.assertRaisesRegex(ValueError, 'duplicate/count'): self.merge()

    def test_duplicate_root_observation_rejected(self):
        self.r['observations'][1] = copy.deepcopy(self.r['observations'][0])
        with self.assertRaisesRegex(ValueError, 'duplicate/count'): self.merge()

    def test_earlier_check_cannot_be_recounted_inside_component(self):
        earlier = self.audit['structure_spot_checks'][0]['rsid']
        node = self.e['nodes'][0]
        node['measurement']['source_records'].append(next(r for r in self.p['records'] if r['bindingdb_reactant_set_id'] == earlier))
        with self.assertRaisesRegex(ValueError, 'earlier checks unexpectedly'): self.merge()

    def test_source_alias_mismatch(self):
        self.rows[self.s['records'][0]['rsid']]['aliases'] = ['I-2030']
        with self.assertRaisesRegex(ValueError, 'reconciliation identity'): self.merge()

    def test_source_endpoint_mismatch(self):
        self.p['metadata']['endpoint'] = 'Ki (nM)'
        with self.assertRaisesRegex(ValueError, 'document or assay'): self.merge()

    def test_manual_scope_cannot_be_promoted_to_full_drawing_audit(self):
        self.s['full_original_drawing_identity_audit'] = True
        with self.assertRaisesRegex(ValueError, 'scope'): self.merge()

    def test_exact_receipt_bytes_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); dest = root / q.RECOVERED; dest.mkdir(parents=True)
            for name in ['P2X3-record-dispositions.json', 'US9718790-reconciliation.json',
                         'production-source-repairs-independent-verification.json', *q.P2X3_DRAWING_RECEIPTS]:
                (dest / name).write_bytes((REC / name).read_bytes())
            path = dest / 'P2X3-largest-original-drawing-spotcheck.json'
            path.write_bytes(path.read_bytes() + b' ')
            with self.assertRaisesRegex(ValueError, 'receipt hash mismatch'):
                q.load_source_validation(root)

    def test_exact_root_receipt_bytes_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); dest = root / q.RECOVERED; dest.mkdir(parents=True)
            for name in ['P2X3-record-dispositions.json', 'US9718790-reconciliation.json',
                         'production-source-repairs-independent-verification.json', *q.P2X3_DRAWING_RECEIPTS]:
                (dest / name).write_bytes((REC / name).read_bytes())
            path = dest / 'P2X3-largest-root-visual-review.json'
            path.write_bytes(path.read_bytes() + b' ')
            with self.assertRaisesRegex(ValueError, 'receipt hash mismatch'):
                q.load_source_validation(root)

    def test_cross_receipt_evidence_pin_mismatch(self):
        env_rel = 'environments/' + q.P2X3_ENV + '.json'
        self.r['evidence_sha256'][env_rel] = '0' * 64
        docs = dict(zip(q.P2X3_DRAWING_RECEIPTS, [self.s, self.r]))
        with self.assertRaisesRegex(ValueError, 'evidence pin mismatch'):
            q._p2x3_drawing_extension(Path('/unused'), lambda name, *args: docs[name], self.a, self.rows,
                                      self.retained, {q.P2X3_POOL: self.source_hash})

    def test_source_application_evidence_pin_mismatch(self):
        docs = dict(zip(q.P2X3_DRAWING_RECEIPTS, [self.s, self.r]))
        with self.assertRaisesRegex(ValueError, 'application and drawing receipts'):
            q._p2x3_drawing_extension(Path('/unused'), lambda name, *args: docs[name], self.a, self.rows,
                                      self.retained, {q.P2X3_POOL: '0' * 64})

    def test_current_source_and_environment_bytes_must_match_review(self):
        paths = [q.RECOVERED + 'P2X3-record-dispositions.json', q.RECOVERED + 'US9718790-reconciliation.json',
                 'reports/pool_builds/' + q.P2X3_POOL + '.json', 'data/curated_pools/' + q.P2X3_POOL + '.json']
        docs = dict(zip(q.P2X3_DRAWING_RECEIPTS, [self.spot, self.review]))
        rows = {r['rsid']:r for r in self.reconciliation['records'] if r['assay_key']=='398_1'}
        for changed in ['data/curated_pools/' + q.P2X3_POOL + '.json', 'environments/' + q.P2X3_ENV + '.json']:
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for rel in paths:
                    path = root / rel; path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes((ROOT / rel).read_bytes())
                path = root / changed; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b'{}')
                with self.assertRaisesRegex(ValueError, 'current evidence hash mismatch'):
                    q._p2x3_drawing_extension(root, lambda name, *args: docs[name], self.audit, rows,
                                              set(self.audit['retained_rsids']), {q.P2X3_POOL:self.source_hash})

    def test_represented_checks_deduplicate_duplicate_embedded_rows(self):
        records = [r['current_source_record'] for r in self.spot['records']]
        result = self.qualification(records + records)
        self.assertEqual(len(result['represented_original_structure_spot_checks']), 3)
        self.assertEqual(result['source_assay_original_structure_spot_check_count'], 6)
        self.assertEqual(result['represented_unique_rsids'], 3)

    def test_generator_rows_still_receive_identity_validation(self):
        records = [copy.deepcopy(self.spot['records'][0]['current_source_record'])]
        records[0]['source_compound_id'] = 'BDBM999999'
        with self.assertRaisesRegex(ValueError, 'represented reviewed source record'):
            self.qualification(iter(records))

    def test_unrepresented_checks_not_exposed(self):
        known = {r['rsid'] for r in self.evidence['original_structure_spot_checks']}
        record = next(r for r in self.pool['records'] if r['bindingdb_reactant_set_id'] not in known)
        result = self.qualification([record])
        self.assertEqual(result['represented_original_structure_spot_checks'], [])
        self.assertEqual(result['source_assay_original_structure_spot_check_count'], 6)

    def test_changed_input_does_not_inherit_drawings(self):
        result = self.qualification([self.spot['records'][0]['current_source_record']], digest='0' * 64)
        self.assertFalse(result['numeric_alias_unit_audit'])
        self.assertEqual(result['represented_original_structure_spot_checks'], [])

    def test_wrong_assay_has_no_source_audit(self):
        result = self.qualification([self.spot['records'][0]['current_source_record']], assay='398_2')
        self.assertEqual(result['status'], 'no_original_source_audit_declared')

    def test_real_largest_environment_readonly_qualification_smoke(self):
        self.assertEqual(len(self.env['nodes']), 1608)
        embedded = [r for n in self.env['nodes'] for r in n['measurement']['source_records']]
        result = self.qualification(embedded)
        checks = result['represented_original_structure_spot_checks']
        self.assertEqual({r['alias']:r['current_value_nM'] for r in checks}, {'I-1500':897.0,'I-1501':11.0,'I-2030':6.0})
        self.assertEqual(len(checks), 3)
        self.assertFalse({r['rsid'] for r in self.audit['structure_spot_checks']} & {r['bindingdb_reactant_set_id'] for r in embedded})
        for key in ('source_gold', 'full_original_drawing_identity_audit', 'independent_experimental_replication'):
            self.assertFalse(result[key])
        self.assertEqual(result['held_rsids_represented'], []); self.assertEqual(result['unmapped_rsids'], [])
        self.assertIn('targeted checks', result['drawing_review_scope'])
        self.assertIn('stereoisomeric purity', result['drawing_review_scope'])
        self.assertIn('imino E/Z', result['drawing_review_scope'])
        for name, digest in q.P2X3_DRAWING_RECEIPTS.items():
            rel = q.RECOVERED + name
            self.assertIn(rel, result['evidence_files'])
            self.assertIn({'file':rel,'sha256':digest}, self.files)

    def test_other_patent_qualification_documents_and_results_unchanged(self):
        spec = importlib.util.spec_from_file_location('prior_qualification_snapshot', PRIOR)
        old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
        before, _ = old.load_source_validation(ROOT)
        for patent in ['US9260425', 'US9796708', 'US10774051', 'US11124486']:
            with self.subTest(patent=patent):
                self.assertEqual(before[patent], self.documents[patent])
                meta = {'document':patent,'assay_key':before[patent]['assay_key']}
                embedded = [{'bindingdb_reactant_set_id':before[patent]['records'][0]['rsid']}]
                self.assertEqual(old.source_validation(meta, {}, embedded, before), q.source_validation(meta, {}, embedded, self.documents))


if __name__ == '__main__':
    unittest.main()
