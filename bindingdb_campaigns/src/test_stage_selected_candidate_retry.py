"""Temporary fixtures/stub workers only; never run a production chemistry job."""
import copy
import gzip
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

import stage_selected_candidate_retry as retry


class Fixture:
    def __init__(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.pid = 'bindingdb_patents_fixture'
        self.stage_rel = retry.STAGING + '/one'
        self.pins_path = self.root / 'bindingdb_campaigns/src/fixture_pins.json'
        self.pool_rel = 'bindingdb_campaigns/data/curated_pools/' + self.pid + '.json'
        self.report_rel = 'bindingdb_campaigns/reports/pool_builds/' + self.pid + '.json'
        self.graph_rel = 'bindingdb_campaigns/graphs/' + self.pid + '__f416648f.json.gz'
        self.rows = [{'id': 'r' + str(i), 'source_compound_id': str(i), 'endpoint': 'Ki',
                      'value': i, 'unit': 'nM', 'relation': '=', 'exact': True} for i in range(1, 5)]
        self.nodes = [{'id': 'n' + str(i), 'smiles': 'C' * i, 'source_ids': ['r' + str(i)],
                       'measurement': {'p_activity': 9 - i / 10, 'endpoint': 'Ki', 'original_unit': 'nM',
                                       'source_records': [self.rows[i - 1]]}} for i in range(1, 5)]
        self.edges = [{'source': 'n1', 'target': 'n2', 'edit': {'kind': 'substitution', 'witnesses': [{'shared_core': 'C'}]}},
                      {'source': 'n2', 'target': 'n3', 'edit': {'kind': 'substitution', 'witnesses': [{'shared_core': 'C'}]}}]
        self.graph = {'nodes': self.nodes, 'edges': self.edges, 'rules': {'unchanged': True}}
        self.pool = {'pool_id': self.pid, 'source': 'bindingdb_patents',
                     'metadata': {'target': 'Fixture target', 'assay': 'fixture_only', 'endpoint': 'Ki'}, 'records': self.rows}
        self.failure = {'stage': 'fixed_core_decomposition', 'source_series': 'unspecified', 'component': 0,
                        'core_smarts': '[#6]', 'detail': 'operation timed out'}
        self.attempt = {'source_series': 'unspecified', 'component': 0, 'nodes': 3, 'core_smarts': '[#6]',
                        'proposal': {'core_smarts': '[#6]', 'core_atoms': 1}, 'matching_strategy': 'Greedy',
                        'error': 'operation timed out', 'failed_tries': [{'timeout_seconds': 180, 'detail': 'timeout'}]}
        self.old_eid = self.pid + '__old_success'
        self.old_summary = {'environment_id': self.old_eid, 'file': 'environments/' + self.old_eid + '.json',
                            'nodes': 2, 'edges': 1, 'source_series': 'unspecified'}
        self.old_obj = {'environment_id': self.old_eid, 'nodes': self.nodes[:2], 'edges': self.edges[:1],
                       'metadata': {'matching_strategy': 'Greedy', 'preserve_me': ['unchanged']}}
        self.report = {'pool_id': self.pid, 'builder_version': retry.VERSION, 'input_file': self.pool_rel.split('/', 1)[1],
                       'status': 'needs_retry', 'computational_failures': [self.failure], 'series_attempts': [self.attempt],
                       'alignment_recovery': {'verification_status': 'failed', 'important_original_strategy': 'Greedy'},
                       'environments': [self.old_summary], 'normalization': [{'source_series': 'unspecified',
                       'valid_measured_nodes': 4, 'represented_nodes': 2, 'local_edges': 2}],
                       'unrepresented_normalized_nodes': [{'node_id': 'n3'}, {'node_id': 'n4'}]}
        self.producers = {role: 'bindingdb_campaigns/src/' + role + '.py' for role in retry.ROLES}
        for rel in self.producers.values():
            self.write(rel, b'# immutable stub producer\n')
        self.pins = {'schema': retry.SCHEMA, 'builder_version': retry.VERSION, 'pool_id': self.pid,
                     'report_file': self.report_rel, 'input_file': self.pool_rel, 'raw_graph_file': self.graph_rel,
                     'producers': self.producers, 'rdkit_timeout_seconds': 600, 'wall_timeout_seconds': 900,
                     'software': {'python': sys.version.split()[0], 'python_executable': str(Path(sys.executable).resolve()),
                                  'rdkit': importlib.metadata.version('rdkit'), 'rdkit_runtime': '2026.09.1',
                                  'networkx': importlib.metadata.version('networkx')}, 'derived_greedy_sha256': 'fixture'}
        self.persist()

    def write(self, rel, obj):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(obj if isinstance(obj, bytes) else retry.encoded(obj))

    def persist(self):
        self.write(self.pool_rel, self.pool)
        self.report['input_sha256'] = retry.sha((self.root / self.pool_rel).read_bytes())
        self.write(self.report_rel, self.report)
        self.write(self.graph_rel, gzip.compress(retry.encoded(self.graph), mtime=0))
        self.write('bindingdb_campaigns/' + self.old_summary['file'], self.old_obj)
        self.pins['existing_environment_files'] = ['bindingdb_campaigns/' + self.old_summary['file']]
        self.pins['existing_environment_count'] = 1
        self.pins['raw_graph_canonical_sha256'] = retry.digest(self.graph)
        self.pins['failure_set'] = copy.deepcopy(self.report['computational_failures'])
        self.pins['candidate'] = {'failure_index': 0, 'failure': copy.deepcopy(self.failure), 'prior_attempt': copy.deepcopy(self.attempt),
            'node_ids': ['n1', 'n2', 'n3'], 'node_count': 3, 'edge_count': 2,
            'sorted_node_ids_sha256': retry.sha(json.dumps(['n1', 'n2', 'n3']).encode()),
            'raw_edges_sha256': retry.digest(self.edges)}
        paths = [self.pool_rel, self.report_rel, self.graph_rel, *self.producers.values(), *self.pins['existing_environment_files']]
        self.pins['files'] = {rel: {'sha256': retry.sha((self.root / rel).read_bytes()),
                                   'bytes': (self.root / rel).stat().st_size} for rel in paths}
        self.save_pins()

    def save_pins(self):
        self.pins_path.write_bytes(retry.encoded(self.pins))
        self.pins_hash = retry.sha(self.pins_path.read_bytes())

    def production_bytes(self):
        return {str(p.relative_to(self.root)): p.read_bytes() for p in self.root.rglob('*')
                if p.is_file() and not p.is_relative_to(self.root / retry.STAGING)}

    def run(self, runner):
        return retry.stage_retry(self.root, self.pins_path, self.pins_hash, self.stage_rel, runner=runner)

    def success(self, command, stage):
        local = retry.subgraph(self.graph, ['n1', 'n2', 'n3'])
        for edge in local['edges']:
            edge['series_edit'] = {'kind': 'one_fixed_scaffold_R_group_changed'}
        local['series_audit'] = {'core_smarts': '[#6]', 'candidate_nodes': 3, 'candidate_edges': 2,
                                 'node_exclusions': [], 'edge_rejection_counts': {}}
        retry.write_new(stage, 'filtered_candidate.json', local)
        eid = self.new_eid()
        obj = {'environment_id': eid, 'nodes': local['nodes'], 'edges': local['edges'],
               'metadata': {'source_metadata': self.pool['metadata'], 'source_pool_id': self.pid}}
        summary = {'environment_id': eid, 'file': 'environments/' + eid + '.json', 'nodes': 3, 'edges': 2,
                   'source_series': 'unspecified'}
        path = retry.write_new(stage, summary['file'], obj)
        retry.write_new(stage, 'worker_result.json', {'status': 'success', 'method': retry.METHOD,
            'pins_sha256': self.pins_hash, 'environments': [summary], 'files': {
                'filtered_candidate.json': retry.sha((stage / 'filtered_candidate.json').read_bytes()),
                summary['file']: retry.sha(path.read_bytes())}})
        return {'status': 'exited', 'returncode': 0}

    def new_eid(self):
        return self.pid + '__' + retry.sha(json.dumps(['unspecified', '[#6]', ['n1', 'n2', 'n3']],
                                                     separators=(',', ':')).encode())[:12]


class CandidateRetryTests(unittest.TestCase):
    def setUp(self):
        self.f = Fixture()
        self.addCleanup(self.f.temp.cleanup)

    def proposal(self):
        return json.loads((self.f.root / self.f.stage_rel / 'report_proposal.json').read_text())

    def test_success_is_additive_gated_and_never_mutates_production(self):
        before = self.f.production_bytes(); calls = []
        def runner(cmd, stage):
            calls.append(cmd); return self.f.success(cmd, stage)
        self.assertEqual(self.f.run(runner), 'staged_success_pending_review')
        self.assertEqual(before, self.f.production_bytes()); self.assertEqual(len(calls), 1)
        p = self.proposal(); report = p['report']
        self.assertEqual(p['publication_status'], 'not_applied')
        self.assertEqual(p['recommended_status_after_review'], 'complete')
        self.assertEqual(report['status'], 'needs_retry')
        self.assertEqual(report['computational_failures'][0]['stage'], 'candidate_only_review')
        self.assertEqual(report['environments'][0], self.f.old_summary)
        self.assertEqual(report['alignment_recovery'], self.f.report['alignment_recovery'])
        self.assertEqual(report['series_attempts'][0], self.f.attempt)
        self.assertEqual(report['series_attempts'][1]['successful_timeout_budget'], 600)
        self.assertEqual(report['normalization'][0]['represented_nodes'], 3)
        self.assertEqual(report['unrepresented_normalized_nodes'], [{'node_id': 'n4'}])
        self.assertEqual(len(report['environments']), 2)

    def test_worker_failure_preserves_failed_report_and_writes_proposal(self):
        before = self.f.production_bytes()
        status = self.f.run(lambda *args: {'status': 'exited', 'returncode': 1})
        p = self.proposal()
        self.assertEqual(status, 'worker_failed'); self.assertEqual(p['recommended_status_after_review'], 'needs_retry')
        self.assertEqual(p['report']['computational_failures'], self.f.report['computational_failures'])
        self.assertEqual(p['report']['series_attempts'], self.f.report['series_attempts'])
        self.assertEqual(before, self.f.production_bytes())

    def test_successful_filter_with_no_connected_outputs_is_explicit(self):
        def runner(cmd, stage):
            filtered = retry.subgraph(self.f.graph, [])
            filtered['series_audit'] = {'core_smarts': '[#6]', 'candidate_nodes': 3, 'candidate_edges': 2,
                'node_exclusions': [{'node_id': 'n' + str(i), 'reason': 'fixture_exclusion'} for i in range(1, 4)],
                'edge_rejection_counts': {'endpoint_not_validly_decomposed': 2}}
            path = retry.write_new(stage, 'filtered_candidate.json', filtered)
            retry.write_new(stage, 'worker_result.json', {'status': 'success', 'method': retry.METHOD,
                'pins_sha256': self.f.pins_hash, 'environments': [],
                'files': {'filtered_candidate.json': retry.sha(path.read_bytes())}})
            return {'status': 'exited', 'returncode': 0}
        self.f.run(runner)
        p = self.proposal()
        self.assertEqual(p['new_environments'], [])
        self.assertEqual(p['recommended_status_after_review'], 'complete')
        self.assertEqual(p['report']['normalization'][0]['represented_nodes'], 2)
        self.assertEqual(p['report']['environments'], self.f.report['environments'])
        self.assertEqual(len(p['report']['series_attempts'][-1]['node_exclusions']), 3)

    def test_captured_pins_are_byte_identical(self):
        self.f.run(lambda *a: {'status': 'wall_timeout', 'returncode': -9})
        self.assertEqual((self.f.root / self.f.stage_rel / 'pins.json').read_bytes(), self.f.pins_path.read_bytes())

    def test_timeout_proposal_preserves_every_original_output(self):
        before = self.f.production_bytes()
        self.assertEqual(self.f.run(lambda *a: {'status': 'wall_timeout', 'returncode': -9}), 'wall_timeout')
        self.assertEqual(self.proposal()['new_environments'], [])
        self.assertEqual(before, self.f.production_bytes())

    def test_real_small_subprocess_deadline_kills_and_reaps(self):
        stage = self.f.root / 'tiny-deadline'; stage.mkdir()
        start = time.monotonic()
        result = retry.bounded_subprocess([sys.executable, '-B', '-c', 'import time; time.sleep(30)'], stage, timeout=0.1)
        self.assertEqual(result['status'], 'wall_timeout'); self.assertTrue(result['reaped'])
        self.assertLess(time.monotonic() - start, 5)
        with self.assertRaises(ProcessLookupError): os.kill(result['pid'], 0)

    def test_real_small_subprocess_exit_failure(self):
        stage = self.f.root / 'tiny-failure'; stage.mkdir()
        result = retry.bounded_subprocess([sys.executable, '-B', '-c', 'raise ValueError("fixture")'], stage, timeout=5)
        self.assertEqual(result['status'], 'exited'); self.assertNotEqual(result['returncode'], 0)
        self.assertIn(b'ValueError', (stage / 'worker.log').read_bytes())

    def test_one_attempt_stage_cannot_be_reused(self):
        self.f.run(lambda *a: {'status': 'wall_timeout', 'returncode': -9})
        with self.assertRaisesRegex(retry.RetryError, 'reuse'):
            self.f.run(lambda *a: self.fail('runner must not execute twice'))

    def test_wrong_pins_manifest_hash(self):
        self.f.pins_hash = '0' * 64
        with self.assertRaisesRegex(retry.RetryError, 'Pins manifest hash'):
            self.f.run(lambda *a: self.fail('must not run'))

    def test_initial_source_drift_rejected_before_stage_creation(self):
        (self.f.root / self.f.pool_rel).write_text('{}')
        with self.assertRaisesRegex(retry.RetryError, 'Pin drift'):
            self.f.run(lambda *a: self.fail('must not run'))
        self.assertFalse((self.f.root / self.f.stage_rel).exists())

    def test_producer_drift_rejected(self):
        (self.f.root / self.f.producers['series']).write_text('# changed')
        with self.assertRaisesRegex(retry.RetryError, 'Pin drift'):
            self.f.run(lambda *a: self.fail('must not run'))

    def test_existing_environment_drift_rejected(self):
        (self.f.root / ('bindingdb_campaigns/' + self.f.old_summary['file'])).write_text('{}')
        with self.assertRaisesRegex(retry.RetryError, 'Pin drift'):
            self.f.run(lambda *a: self.fail('must not run'))

    def test_input_drift_during_worker_blocks_proposal(self):
        def runner(cmd, stage):
            result = self.f.success(cmd, stage)
            (self.f.root / self.f.pool_rel).write_text('{}')
            return result
        with self.assertRaisesRegex(retry.RetryError, 'Pin drift'): self.f.run(runner)
        self.assertTrue((self.f.root / self.f.stage_rel / 'attention.json').exists())
        self.assertFalse((self.f.root / self.f.stage_rel / 'report_proposal.json').exists())

    def test_added_live_output_is_path_set_drift(self):
        self.f.write('bindingdb_campaigns/environments/' + self.f.pid + '__extra.json', {})
        with self.assertRaisesRegex(retry.RetryError, 'path-set drift'):
            self.f.run(lambda *a: self.fail('must not run'))

    def test_missing_live_output_fails_closed(self):
        (self.f.root / ('bindingdb_campaigns/' + self.f.old_summary['file'])).unlink()
        with self.assertRaises(FileNotFoundError): self.f.run(lambda *a: self.fail('must not run'))

    def test_changed_candidate_membership(self):
        self.f.pins['candidate']['node_ids'] = ['n1', 'n2', 'n4']; self.f.save_pins()
        with self.assertRaisesRegex(retry.RetryError, 'membership'):
            self.f.run(lambda *a: self.fail('must not run'))

    def test_changed_candidate_core(self):
        self.f.pins['candidate']['prior_attempt']['core_smarts'] = '[#7]'; self.f.save_pins()
        with self.assertRaisesRegex(retry.RetryError, 'strategy/proposal'):
            self.f.run(lambda *a: self.fail('must not run'))

    def test_changed_candidate_edges(self):
        self.f.pins['candidate']['raw_edges_sha256'] = '0' * 64; self.f.save_pins()
        with self.assertRaisesRegex(retry.RetryError, 'raw edges'):
            self.f.run(lambda *a: self.fail('must not run'))

    def test_extra_failure_not_silently_cleared(self):
        self.f.report['computational_failures'].append({'stage': 'other'})
        self.f.persist()
        with self.assertRaisesRegex(retry.RetryError, 'Failed-candidate set'):
            self.f.run(lambda *a: self.fail('must not run'))

    def test_raw_measurements_must_belong_to_own_pool(self):
        self.f.graph['nodes'][0]['measurement']['source_records'] = [{'id': 'foreign', 'endpoint': 'IC50'}]
        self.f.persist()
        with self.assertRaisesRegex(retry.RetryError, 'source record'):
            self.f.run(lambda *a: self.fail('must not run'))

    def test_different_byte_environment_id_collision(self):
        old_path = self.f.root / ('bindingdb_campaigns/' + self.f.old_summary['file']); old_path.unlink()
        self.f.old_eid = self.f.new_eid()
        self.f.old_summary.update(environment_id=self.f.old_eid, file='environments/' + self.f.old_eid + '.json')
        self.f.old_obj['environment_id'] = self.f.old_eid
        self.f.persist()
        before = self.f.production_bytes()
        with self.assertRaisesRegex(retry.RetryError, 'collision'): self.f.run(self.f.success)
        self.assertEqual(before, self.f.production_bytes())

    def test_changed_worker_measurement_rejected_even_if_rehashed(self):
        def runner(cmd, stage):
            result = self.f.success(cmd, stage)
            path = stage / 'filtered_candidate.json'; obj = json.loads(path.read_text())
            obj['nodes'][0]['measurement']['p_activity'] = 100
            path.write_bytes(retry.encoded(obj))
            result_path = stage / 'worker_result.json'; payload = json.loads(result_path.read_text())
            payload['files']['filtered_candidate.json'] = retry.sha(path.read_bytes())
            result_path.write_bytes(retry.encoded(payload))
            return result
        with self.assertRaisesRegex(retry.RetryError, 'source measurement'): self.f.run(runner)

    def test_forged_edge_rejected_even_if_rehashed(self):
        def runner(cmd, stage):
            result = self.f.success(cmd, stage); path = stage / 'filtered_candidate.json'
            obj = json.loads(path.read_text()); obj['edges'][0]['target'] = 'n3'; path.write_bytes(retry.encoded(obj))
            rp = stage / 'worker_result.json'; payload = json.loads(rp.read_text())
            payload['files']['filtered_candidate.json'] = retry.sha(path.read_bytes()); rp.write_bytes(retry.encoded(payload))
            return result
        with self.assertRaisesRegex(retry.RetryError, 'filtered edge'): self.f.run(runner)

    def test_missing_success_result_is_attention_not_completion(self):
        with self.assertRaises(FileNotFoundError): self.f.run(lambda *a: {'status': 'exited', 'returncode': 0})
        self.assertFalse((self.f.root / self.f.stage_rel / 'completion.json').exists())

    def test_staged_hash_corruption(self):
        def runner(cmd, stage):
            result = self.f.success(cmd, stage); (stage / 'filtered_candidate.json').write_text('{}'); return result
        with self.assertRaisesRegex(retry.RetryError, 'hash mismatch'): self.f.run(runner)

    def test_unlisted_staged_output(self):
        def runner(cmd, stage):
            result = self.f.success(cmd, stage); retry.write_new(stage, 'environments/extra.json', {}); return result
        with self.assertRaisesRegex(retry.RetryError, 'Unexpected staged'): self.f.run(runner)

    def test_path_escape_and_live_stage_forbidden(self):
        for stage in ('../escaped', 'bindingdb_campaigns/environments', 'bindingdb_campaigns/staging/candidate_retry'):
            with self.subTest(stage=stage), self.assertRaises(retry.RetryError):
                retry.stage_retry(self.f.root, self.f.pins_path, self.f.pins_hash, stage,
                                  runner=lambda *a: self.fail('must not run'))

    def test_symlink_stage_parent_forbidden(self):
        path = self.f.root / retry.STAGING; path.parent.mkdir(parents=True)
        path.symlink_to(self.f.root / 'bindingdb_campaigns/environments', target_is_directory=True)
        with self.assertRaisesRegex(retry.RetryError, 'Symlink'):
            self.f.run(lambda *a: self.fail('must not run'))

    def test_missing_producer_pin_rejected(self):
        del self.f.pins['files'][self.f.producers['runtime']]; self.f.save_pins()
        with self.assertRaisesRegex(retry.RetryError, 'no pin'):
            self.f.run(lambda *a: self.fail('must not run'))

    def test_nonreviewed_budget_rejected(self):
        self.f.pins['rdkit_timeout_seconds'] = 0; self.f.save_pins()
        with self.assertRaisesRegex(retry.RetryError, '600/900'):
            self.f.run(lambda *a: self.fail('must not run'))

    def test_software_version_drift_rejected(self):
        self.f.pins['software']['rdkit'] = 'wrong'; self.f.save_pins()
        with self.assertRaisesRegex(retry.RetryError, 'rdkit version'):
            self.f.run(lambda *a: self.fail('must not run'))

    def test_ast_function_extraction_omits_top_level_side_effects(self):
        path = self.f.root / 'extract.py'
        path.write_text('raise RuntimeError("must not execute")\ndef add(a, b):\n    return a+b\n')
        ns = retry.extracted(path, ['add'], {})
        self.assertEqual(ns['add'](2, 3), 5)

    def test_worker_mechanics_use_one_600_second_filter_and_only_staged_emitter(self):
        # No RDKit molecule is created. The frozen helpers are replaced only in
        # this temporary fixture by strict spies; production code is not patched.
        factory = '''
raise RuntimeError('top-level recovery import is forbidden')
def greedy_module():
    calls = 0
    def filter_series(graph, core, **kwargs):
        nonlocal calls
        calls += 1
        if calls != 1 or kwargs['timeout_seconds'] != 600 or kwargs['compute_metrics'] is not False:
            raise ValueError('wrong retry budget/count')
        if core != '[#6]' or kwargs['node_ids'] != ['n1','n2','n3']:
            raise ValueError('candidate drift')
        import copy
        result = copy.deepcopy(graph)
        for edge in result['edges']:
            edge['series_edit'] = {'kind':'one_fixed_scaffold_R_group_changed'}
        result['series_audit'] = {'core_smarts':core,'candidate_nodes':3,'candidate_edges':2,
            'node_exclusions':[],'edge_rejection_counts':{},'fixture_call_count':calls}
        return result
    return types.SimpleNamespace(filter_series=filter_series), {
        'frozen_series_sha256':sha((builder.ROOT / 'src/series.py').read_bytes()),
        'derived_series_sha256':'fixture'}
'''
        emitter = '''
raise RuntimeError('top-level builder import is forbidden')
def subgraph(g, ids):
    return g
def connected(g):
    return [sorted(n['id'] for n in g['nodes'])]
def emit(pool, graph, ids, core_proposal, source_series, ordinal):
    eid = pool['pool_id']+'__'+hashlib.sha256(json.dumps([source_series,graph['series_audit']['core_smarts'],ids],separators=(',',':')).encode()).hexdigest()[:12]
    obj = {'environment_id':eid,'nodes':graph['nodes'],'edges':graph['edges'],
        'metadata':{'source_metadata':pool['metadata'],'source_pool_id':pool['pool_id']}}
    save(ROOT/'environments'/(eid+'.json'),obj)
    return {'environment_id':eid,'file':'environments/'+eid+'.json','nodes':len(ids),
        'edges':len(graph['edges']),'source_series':source_series}
'''
        self.f.write(self.f.producers['recovery'], factory.encode())
        self.f.write(self.f.producers['builder'], emitter.encode()); self.f.persist()
        before = self.f.production_bytes()
        stage = self.f.root / self.f.stage_rel; stage.mkdir(parents=True)
        fake_graph = types.ModuleType('medchem_env.graph')
        fake_graph.__file__ = str(self.f.root / self.f.producers['graph'])
        fake_graph.graph_metrics = lambda *a: self.fail('stub emitter must not compute metrics')
        fake_runtime = types.ModuleType('medchem_env.runtime')
        fake_runtime.__file__ = str(self.f.root / self.f.producers['runtime'])
        fake_runtime.MeasuredPool = object
        fake_rdkit = types.ModuleType('rdkit'); fake_rdkit.__version__ = '2026.09.1'
        with mock.patch.dict(sys.modules, {'rdkit':fake_rdkit, 'medchem_env.graph':fake_graph,
                                          'medchem_env.runtime':fake_runtime}), mock.patch.object(sys, 'path', list(sys.path)):
            retry.chemical_worker(self.f.root, stage, self.f.pins, self.f.pins_hash)
        self.assertEqual(before, self.f.production_bytes())
        filtered = json.loads((stage / 'filtered_candidate.json').read_text())
        self.assertEqual(filtered['series_audit']['fixture_call_count'], 1)
        self.assertEqual(filtered['series_audit']['matching_strategy'], 'Greedy')
        result = json.loads((stage / 'worker_result.json').read_text())
        self.assertEqual(len(result['environments']), 1)
        ctx = retry.context(self.f.root, self.f.pins)
        proposal = retry.reconcile(self.f.root, stage, self.f.pins, self.f.pins_hash, ctx,
                                   {'status':'exited','returncode':0})
        self.assertEqual(proposal['outcome'], 'staged_success_pending_review')


    def test_duplicate_json_key_rejected(self):
        with self.assertRaisesRegex(retry.RetryError, 'Duplicate'):
            retry.read_json('{"status":"complete","status":"failed"}')

    def test_stable_read_detects_replacement(self):
        path = self.f.root / self.f.pool_rel
        original = Path.read_bytes
        def change(p):
            raw = original(p)
            if p == path: p.write_bytes(raw + b' ')
            return raw
        with mock.patch.object(Path, 'read_bytes', change), self.assertRaisesRegex(retry.RetryError, 'Read-raced'):
            retry.stable_read(path)




class TwoFailureFixture(Fixture):
    def __init__(self, selected=0):
        super().__init__()
        self.selected = selected
        row = {'id': 'r5', 'source_compound_id': '5', 'endpoint': 'Ki',
               'value': 5, 'unit': 'nM', 'relation': '=', 'exact': True}
        node = {'id': 'n5', 'smiles': 'CCCCC', 'source_ids': ['r5'],
                'measurement': {'p_activity': 8.5, 'endpoint': 'Ki', 'original_unit': 'nM', 'source_records': [row]}}
        self.rows.append(row); self.nodes.append(node)
        self.edges.append({'source': 'n4', 'target': 'n5', 'edit': {'kind': 'substitution', 'witnesses': [{'shared_core': 'CC'}]}})
        self.other_failure = {**copy.deepcopy(self.failure), 'component': 1, 'core_smarts': '[#6]-[#6]',
                              'detail': 'second independent timeout', 'preserve_annotation': {'do_not_change': [1, 2]}}
        self.other_attempt = {**copy.deepcopy(self.attempt), 'component': 1, 'core_smarts': '[#6]-[#6]',
                              'nodes': 2, 'proposal': {'core_smarts': '[#6]-[#6]', 'core_atoms': 2}}
        self.report['computational_failures'].append(self.other_failure)
        self.report['series_attempts'].append(self.other_attempt)
        self.report['normalization'][0].update(valid_measured_nodes=5, local_edges=3)
        self.report['unrepresented_normalized_nodes'].append({'node_id': 'n5'})
        self.persist()

    def persist(self):
        super().persist()
        if not hasattr(self, 'selected'):
            return
        index = self.selected
        failure = self.report['computational_failures'][index]
        attempt = self.report['series_attempts'][index]
        ids = retry.components(self.graph)[failure['component']]
        edges = retry.subgraph(self.graph, ids)['edges']
        self.pins['candidate'] = {'failure_index': index, 'failure': copy.deepcopy(failure),
            'prior_attempt': copy.deepcopy(attempt), 'node_ids': ids, 'node_count': len(ids),
            'edge_count': len(edges), 'sorted_node_ids_sha256': retry.sha(json.dumps(ids).encode()),
            'raw_edges_sha256': retry.digest(edges)}
        self.save_pins()

    def success(self, command, stage):
        candidate = self.pins['candidate']; ids = candidate['node_ids']
        local = retry.subgraph(self.graph, ids)
        for edge in local['edges']:
            edge['series_edit'] = {'kind': 'one_fixed_scaffold_R_group_changed'}
        local['series_audit'] = {'core_smarts': candidate['failure']['core_smarts'],
            'candidate_nodes': len(ids), 'candidate_edges': len(local['edges']),
            'node_exclusions': [], 'edge_rejection_counts': {}}
        retry.write_new(stage, 'filtered_candidate.json', local)
        eid = self.pid + '__' + retry.sha(json.dumps(['unspecified', candidate['failure']['core_smarts'], ids],
                                                    separators=(',', ':')).encode())[:12]
        obj = {'environment_id': eid, 'nodes': local['nodes'], 'edges': local['edges'],
               'metadata': {'source_metadata': self.pool['metadata'], 'source_pool_id': self.pid}}
        summary = {'environment_id': eid, 'file': 'environments/' + eid + '.json', 'nodes': len(ids),
                   'edges': len(local['edges']), 'source_series': 'unspecified'}
        path = retry.write_new(stage, summary['file'], obj)
        retry.write_new(stage, 'worker_result.json', {'status': 'success', 'method': retry.METHOD,
            'pins_sha256': self.pins_hash, 'environments': [summary], 'files': {
                'filtered_candidate.json': retry.sha((stage / 'filtered_candidate.json').read_bytes()),
                summary['file']: retry.sha(path.read_bytes())}})
        return {'status': 'exited', 'returncode': 0}


class SelectedCandidateTests(unittest.TestCase):
    def fixture(self, selected=0):
        f = TwoFailureFixture(selected); self.addCleanup(f.temp.cleanup); return f

    def proposal(self, f):
        return json.loads((f.root / f.stage_rel / 'report_proposal.json').read_text())

    def test_first_partial_success_preserves_other_failure_verbatim(self):
        f = self.fixture(); before = f.production_bytes()
        self.assertEqual(f.run(f.success), 'staged_success_pending_review'); p = self.proposal(f)
        self.assertEqual(p['recommended_status_after_review'], 'needs_retry')
        self.assertEqual(p['remaining_prior_failures_if_approved'], [f.other_failure])
        self.assertEqual(p['report']['computational_failures'][:-1], [f.other_failure])
        self.assertEqual(p['report']['computational_failures'][-1]['stage'], 'candidate_only_review')
        self.assertEqual(p['report']['candidate_only_retry']['resolved_prior_failures_if_approved'], [f.failure])
        self.assertEqual(p['report']['series_attempts'][:2], f.report['series_attempts'])
        self.assertEqual(p['report']['alignment_recovery'], f.report['alignment_recovery'])
        self.assertEqual(p['report']['environments'][0], f.old_summary)
        self.assertEqual(before, f.production_bytes())

    def test_second_partial_success_preserves_first_failure_verbatim(self):
        f = self.fixture(1); before = f.production_bytes(); f.run(f.success); p = self.proposal(f)
        self.assertEqual(p['recommended_status_after_review'], 'needs_retry')
        self.assertEqual(p['remaining_prior_failures_if_approved'], [f.failure])
        self.assertEqual(p['report']['computational_failures'][:-1], [f.failure])
        self.assertEqual(p['report']['candidate_only_retry']['resolved_prior_failures_if_approved'], [f.other_failure])
        self.assertEqual(p['report']['series_attempts'][-1]['component'], 1)
        self.assertEqual(p['report']['normalization'][0]['represented_nodes'], 4)
        self.assertEqual(p['report']['unrepresented_normalized_nodes'], [{'node_id': 'n3'}])
        self.assertEqual(before, f.production_bytes())

    def test_failed_selected_worker_preserves_full_failure_set(self):
        f = self.fixture(1); before = f.production_bytes()
        f.run(lambda *a: {'status': 'exited', 'returncode': 1}); p = self.proposal(f)
        self.assertEqual(p['report']['computational_failures'], f.report['computational_failures'])
        self.assertEqual(p['remaining_prior_failures_if_approved'], f.report['computational_failures'])
        self.assertEqual(p['report']['candidate_only_retry']['resolved_prior_failures_if_approved'], [])
        self.assertEqual(p['report']['environments'], f.report['environments'])
        self.assertEqual(before, f.production_bytes())

    def test_timeout_preserves_both_failures_without_attempting_other(self):
        f = self.fixture(); calls = []
        def run(*a): calls.append(a); return {'status': 'wall_timeout', 'returncode': -9}
        f.run(run); p = self.proposal(f)
        self.assertEqual(len(calls), 1)
        self.assertEqual(p['report']['computational_failures'], f.report['computational_failures'])
        self.assertEqual(p['recommended_status_after_review'], 'needs_retry')

    def test_zero_output_success_clears_only_selected_computation(self):
        f = self.fixture()
        def run(cmd, stage):
            filtered = retry.subgraph(f.graph, [])
            filtered['series_audit'] = {'core_smarts': f.failure['core_smarts'], 'candidate_nodes': 3,
                'candidate_edges': 2, 'node_exclusions': [{'node_id': n} for n in ['n1', 'n2', 'n3']],
                'edge_rejection_counts': {'fixture_exclusion': 2}}
            path = retry.write_new(stage, 'filtered_candidate.json', filtered)
            retry.write_new(stage, 'worker_result.json', {'status': 'success', 'method': retry.METHOD,
                'pins_sha256': f.pins_hash, 'environments': [], 'files': {'filtered_candidate.json': retry.sha(path.read_bytes())}})
            return {'status': 'exited', 'returncode': 0}
        f.run(run); p = self.proposal(f)
        self.assertEqual(p['new_environments'], [])
        self.assertEqual(p['remaining_prior_failures_if_approved'], [f.other_failure])
        self.assertEqual(p['recommended_status_after_review'], 'needs_retry')

    def test_changed_unselected_failure_rejected_despite_repinned_report(self):
        f = self.fixture(); f.report['computational_failures'][1]['detail'] = 'changed'
        f.write(f.report_rel, f.report)
        p = f.root / f.report_rel
        f.pins['files'][f.report_rel] = {'sha256': retry.sha(p.read_bytes()), 'bytes': p.stat().st_size}
        f.save_pins()
        with self.assertRaisesRegex(retry.RetryError, 'Failed-candidate set changed'):
            f.run(lambda *a: self.fail('must not run'))

    def test_reordered_failure_set_rejected_despite_repinned_report(self):
        f = self.fixture(); f.report['computational_failures'].reverse(); f.write(f.report_rel, f.report)
        p = f.root / f.report_rel
        f.pins['files'][f.report_rel] = {'sha256': retry.sha(p.read_bytes()), 'bytes': p.stat().st_size}; f.save_pins()
        with self.assertRaisesRegex(retry.RetryError, 'Failed-candidate set changed'):
            f.run(lambda *a: self.fail('must not run'))

    def test_duplicate_failure_identity_rejected(self):
        f = self.fixture(); duplicate = {**copy.deepcopy(f.failure), 'detail': 'different text, same identity'}
        f.report['computational_failures'].append(duplicate); f.persist()
        with self.assertRaisesRegex(retry.RetryError, 'Duplicate failed-candidate identity'):
            f.run(lambda *a: self.fail('must not run'))

    def test_invalid_selection_index_rejected(self):
        for index in [-1, 2, True, '0']:
            with self.subTest(index=index):
                f = self.fixture(); f.pins['candidate']['failure_index'] = index; f.save_pins()
                with self.assertRaisesRegex(retry.RetryError, 'Invalid selected failure index'):
                    f.run(lambda *a: self.fail('must not run'))

    def test_selected_failure_must_match_index(self):
        f = self.fixture(); f.pins['candidate']['failure_index'] = 1; f.save_pins()
        with self.assertRaisesRegex(retry.RetryError, 'Selected failure does not match'):
            f.run(lambda *a: self.fail('must not run'))

    def test_full_failure_set_cannot_be_omitted(self):
        f = self.fixture(); del f.pins['failure_set']; f.save_pins()
        with self.assertRaises(KeyError): f.run(lambda *a: self.fail('must not run'))
        self.assertFalse((f.root / f.stage_rel).exists())

    def test_evidence_identifies_exact_selected_and_full_set(self):
        f = self.fixture(1); ev = retry.evidence(f.pins, f.pins_hash)
        self.assertEqual(ev['selected_failure_index'], 1)
        self.assertEqual(ev['selected_failure'], f.other_failure)
        self.assertEqual(ev['original_failure_set'], f.report['computational_failures'])
        self.assertEqual(ev['original_failure_set_sha256'], retry.digest(f.report['computational_failures']))

    def test_independent_proposals_do_not_claim_combined_completion(self):
        f = self.fixture(); f.run(f.success); first = self.proposal(f)
        f.selected = 1; f.stage_rel = retry.STAGING + '/two'; f.persist(); f.run(f.success); second = self.proposal(f)
        self.assertEqual(first['remaining_prior_failures_if_approved'], [f.other_failure])
        self.assertEqual(second['remaining_prior_failures_if_approved'], [f.failure])
        self.assertEqual(first['recommended_status_after_review'], 'needs_retry')
        self.assertEqual(second['recommended_status_after_review'], 'needs_retry')
        self.assertEqual(len(first['new_environments']), 1); self.assertEqual(len(second['new_environments']), 1)
        self.assertEqual(len(json.loads((f.root / f.report_rel).read_text())['environments']), 1)

    def test_chemical_worker_and_deadlines_ast_unchanged_from_reviewed_tool(self):
        import ast
        source = Path(__file__).with_name('stage_candidate_retry.py').read_bytes()
        self.assertEqual(retry.sha(source), '49b6f964433c7cd7db4c365818ba8f9615e4cbab3453be3c2f77d883232bfad0')
        old = {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
        new = {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(Path(retry.__file__).read_bytes()).body if isinstance(n, ast.FunctionDef)}
        for name in ['chemical_worker', 'assert_filtered', 'extracted', 'bounded_subprocess', 'stage_retry', 'verify',
                     'load_pins', 'secure', 'stable_read', 'components', 'subgraph']:
            self.assertEqual(old[name], new[name], name)
        self.assertEqual((retry.RDKIT_SECONDS, retry.WALL_SECONDS, retry.REAP_SECONDS), (600, 900, 5))


if __name__ == '__main__':
    unittest.main()
