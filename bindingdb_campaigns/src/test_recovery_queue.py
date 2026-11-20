"""Pure coordinator tests: temporary files, injected process probes and stub recovery."""
import copy
import json
from pathlib import Path
import tempfile
import time
import unittest

import recovery_queue as rq


class Fixture:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = (Path(self.tmp.name) / 'bindingdb_campaigns').resolve()
        self.reports = self.root / 'reports'
        self.reports.mkdir(parents=True)
        self.paths = []
        self.events = []
        self.calls = []
        self.identity = {'pid': 101, 'ppid': 1, 'started': 'Mon Oct 19 12:00:00 2026',
                         'command': 'python src/build_environments.py --run-name full_v5 --workers 7'}
        self.live_identity = copy.deepcopy(self.identity)
        self.child = {'pid': 102, 'ppid': 101, 'started': 'Mon Oct 19 12:00:01 2026', 'command': 'worker'}
        self.sleep_calls = []
        self.on_sleep = None
        self.producer = self.root / 'src/producer.py'
        self.producer.parent.mkdir()
        self.producer.write_text('# fixture, no production import\n')
        merge = {'status': 'complete', 'mode': 'apply', 'old_pool_ids': sorted(rq.RETIRED),
                 'new_pool_id': 'bindingdb_patents_fd48421a065e147c', 'spec_sha256': 'reviewed'}
        retirement = {'status': 'complete', 'merge_spec_sha256': 'reviewed', 'entries': []}
        self.pins = {}
        for name, data in [('P2X7_organism_merge_application.json', merge),
                           ('P2X7_output_retirement_application.json', retirement)]:
            path = self.reports / name
            self.write(path, data)
            self.pins['reports/' + name] = rq.sha(path.read_bytes())
        self.manifest = {'builder_version': rq.VERSION, 'inputs': self.paths, 'started_at': time.time() - 5,
                         'parameters': {'run_name': 'full_v5'}, 'software': {},
                         'producer_sha256': {str(self.producer): rq.sha(self.producer.read_bytes())}}
        self.save_manifest(finished=True)
        self.save_events()

    def cleanup(self):
        self.tmp.cleanup()

    @staticmethod
    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data) + '\n')

    def save_manifest(self, finished=True):
        if finished:
            self.manifest.update(finished_at=time.time(), statuses={'needs_retry': len(self.paths)}, unresolved=[])
        else:
            for key in ('finished_at', 'statuses', 'unresolved'):
                self.manifest.pop(key, None)
        self.write(self.reports / 'full_v5_manifest.json', self.manifest)

    def save_events(self, tail=b''):
        (self.reports / 'full_v5_progress.jsonl').write_bytes(
            b''.join((json.dumps(e) + '\n').encode() for e in self.events) + tail)

    def add(self, pid, *, recovery=None, status='needs_retry', event=True):
        source_path = self.root / 'data/curated_pools' / (pid + '.json')
        source = {'pool_id': pid, 'source': 'stub', 'metadata': {},
                  'records': [{'id': pid + ':1', 'smiles': 'CC', 'source_compound_id': '1'}]}
        self.write(source_path, source)
        report = {'pool_id': pid, 'builder_version': rq.VERSION, 'input_file': str(source_path.relative_to(self.root)),
                  'input_sha256': rq.sha(source_path.read_bytes()), 'status': status, 'seconds': 10,
                  'environments': [{'nodes': 2}],
                  'computational_failures': [{'stage': 'fixed_core_decomposition', 'source_series': 'stub',
                                             'component': 0, 'core_smarts': '[#6]'}] if status == 'needs_retry' else []}
        if recovery is not None:
            report['alignment_recovery'] = {'verification_status': recovery}
        self.write(self.report(pid), report)
        self.paths.append(str(source_path))
        if event:
            self.events.append({'pool_id': pid, 'status': status, 'seconds': 10, 'environments': 1, 'nodes': 2})
        self.save_events()
        self.save_manifest()
        return source_path

    def report(self, pid):
        return self.reports / 'pool_builds' / (pid + '.json')

    def recover(self, pid):
        self.calls.append(pid)
        report = json.loads(self.report(pid).read_text())
        report.update(status='complete', computational_failures=[], alignment_recovery={'verification_status': 'passed'})
        self.write(self.report(pid), report)
        return {'pool_id': pid, 'status': 'complete', 'report_sha256': rq.sha(self.report(pid).read_bytes()),
                'environments': 1, 'seconds': 2}

    def probe(self, pid):
        return self.live_identity if pid == 101 else self.child if pid == 102 else None

    def sleep(self, seconds):
        self.sleep_calls.append(seconds)
        if self.on_sleep:
            self.on_sleep()
        else:
            raise AssertionError('Unexpected wait; tests may not poll real processes')

    def queue(self, **kwargs):
        defaults = dict(root=self.root, main_pid=101, producer_names=('src/producer.py',),
                        retirement_pins=self.pins, recover=self.recover, probe=self.probe,
                        children=lambda pid: [self.child], sleep=self.sleep, compatibility_review=None)
        defaults.update(kwargs)
        return rq.Queue(**defaults)

    def journal(self):
        return [json.loads(line) for line in (self.reports / 'alignment_recovery_queue.jsonl').read_text().splitlines()]

    def reviewed_compatibility(self):
        builder = self.root / 'src/build_environments.py'
        recovery = self.root / 'src/recover_alignment.py'
        old, new = b'# original builder\n', b'# reviewed equivalent builder\n'
        builder.write_bytes(new); recovery.write_bytes(b'# reviewed recovery stub\n')
        before, after = rq.sha(old), rq.sha(new)
        self.manifest['producer_sha256'][str(builder)] = before
        self.manifest['producer_sha256'][str(recovery)] = rq.sha(recovery.read_bytes())
        self.save_manifest()
        fixed = {k: v for k, v in self.manifest.items() if k not in {'finished_at', 'statuses', 'unresolved'}}
        review = {'schema_version': '1.0', 'verdict': 'PASS', 'builder_file': str(builder),
                  'before_sha256': before, 'after_sha256': after,
                  'recovery_file': 'src/recover_alignment.py', 'recovery_sha256': rq.sha(recovery.read_bytes()),
                  'default_filter_timeout_budgets_seconds': [10, 60, 180],
                  'checks': {'stub_equivalence_check': True}, 'reviewed_files_stable_during_check': True,
                  'manifest_sha256': rq.sha(json.dumps(fixed, separators=(',', ':')).encode())}
        for version, raw in (('before', old), ('after', new)):
            name = 'reports/retry_history/producer_sources/build_environments__' + rq.sha(raw) + '.py'
            path = self.root / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(raw)
            review[version + '_archived_file'] = name
        path = self.root / 'audits/review.json'; self.write(path, review)
        spec = {'file': 'audits/review.json', 'sha256': rq.sha(path.read_bytes()),
                **{key: review[key] for key in ('before_sha256', 'after_sha256', 'recovery_sha256')}}
        return {'compatibility_review': spec,
                'producer_names': ('src/producer.py', 'src/build_environments.py', 'src/recover_alignment.py')}


class RecoveryQueueTests(unittest.TestCase):
    def setUp(self):
        self.f = Fixture()
        self.addCleanup(self.f.cleanup)

    def states(self, result):
        return {entry['pool_id']: entry for entry in result['candidate_states']}

    def test_sequential_success_and_source_immutability(self):
        a = self.f.add('a'); b = self.f.add('b')
        before = {p: p.read_bytes() for p in (a, b)}
        result = self.f.queue().run()
        self.assertEqual(result['status'], 'drained')
        self.assertEqual(self.f.calls, ['a', 'b'])
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        events = self.f.journal()
        attempts = [e for e in events if e['event'] == 'attempt_start']
        self.assertEqual(len(attempts), 2)
        self.assertTrue(all(e['input_sha256'] and e['report_sha256'] for e in attempts))
        self.assertEqual(len([e for e in events if e['event'] == 'recovery_result']), 2)

    def test_current_complete_skips_historical_retry(self):
        self.f.add('a')
        self.f.recover('a'); self.f.calls.clear()
        self.assertEqual(self.f.queue().run()['status'], 'drained')
        self.assertEqual(self.f.calls, [])

    def test_prior_failed_and_in_progress_do_not_block_independent_pool(self):
        self.f.add('bad', recovery='failed')
        self.f.add('pending', recovery='in_progress')
        self.f.add('good')
        result = self.f.queue().run()
        self.assertEqual(result['status'], 'needs_attention')
        self.assertEqual(self.f.calls, ['good'])
        self.assertEqual(self.states(result)['pending']['state'], 'needs_attention')
        self.assertFalse(result.get('global_stop'))

    def test_at_most_once_after_exception_without_recovery_metadata(self):
        self.f.add('a')
        original = self.f.report('a').read_bytes()
        def crash(pid):
            self.f.calls.append(pid)
            raise RuntimeError('stub failure before recovery writes')
        first = self.f.queue(recover=crash).run()
        self.assertEqual(first['status'], 'needs_attention')
        self.f.report('a').write_bytes(original)
        second = self.f.queue().run()
        self.assertEqual(second['status'], 'needs_attention')
        self.assertEqual(self.f.calls, ['a'])
        self.assertIn('already attempted', self.states(second)['a']['reason'])

    def test_crash_after_durable_attempt_reservation_never_retries(self):
        self.f.add('a')
        def interrupt(pid):
            self.f.calls.append(pid)
            raise KeyboardInterrupt('simulated termination')
        with self.assertRaises(KeyboardInterrupt):
            self.f.queue(recover=interrupt).run()
        result = self.f.queue().run()
        self.assertEqual(result['status'], 'needs_attention')
        self.assertEqual(self.f.calls, ['a'])

    def test_new_source_hash_requires_and_accepts_new_completed_report(self):
        source_path = self.f.add('a')
        original_report = json.loads(self.f.report('a').read_text())
        self.f.queue().run()
        source = json.loads(source_path.read_text()); source['metadata']['revision'] = 2
        self.f.write(source_path, source)
        self.assertEqual(self.f.queue().run()['status'], 'needs_attention')
        original_report['input_sha256'] = rq.sha(source_path.read_bytes())
        self.f.write(self.f.report('a'), original_report)
        result = self.f.queue().run()
        self.assertEqual(result['status'], 'drained')
        self.assertEqual(self.f.calls, ['a', 'a'])

    def test_explicit_corrected_pool_bypasses_obsolete_event_match(self):
        self.f.add('a')
        report = json.loads(self.f.report('a').read_text()); report['seconds'] = 50
        self.f.write(self.f.report('a'), report)
        first = self.f.queue().run()
        self.assertEqual(first['status'], 'needs_attention'); self.assertEqual(self.f.calls, [])
        second = self.f.queue(explicit=['a']).run()
        self.assertEqual(second['status'], 'drained'); self.assertEqual(self.f.calls, ['a'])

    def test_missing_report_is_attention_but_others_run(self):
        self.f.add('missing'); self.f.report('missing').unlink()
        self.f.add('good')
        result = self.f.queue().run()
        self.assertEqual(result['status'], 'needs_attention'); self.assertEqual(self.f.calls, ['good'])
        self.assertIn('missing', self.states(result)['missing']['reason'])

    def test_unknown_missing_input_is_attention(self):
        source = self.f.add('missing'); source.unlink()
        result = self.f.queue().run()
        self.assertEqual(result['status'], 'needs_attention'); self.assertEqual(self.f.calls, [])
        self.assertIn('input is missing', self.states(result)['missing']['reason'])

    def test_explicit_retirement_requires_reviewed_absence(self):
        pid = sorted(rq.RETIRED)[0]
        source = self.f.add(pid); source.unlink(); self.f.report(pid).unlink()
        result = self.f.queue().run()
        self.assertEqual(result['status'], 'drained')
        self.assertEqual(self.states(result)[pid]['state'], 'retired')
        self.assertEqual(self.f.calls, [])
        self.f.write(source, {})
        result = self.f.queue().run()
        self.assertEqual(result['status'], 'needs_attention')
        self.assertIn('reappeared', self.states(result)[pid]['reason'])

    def test_retirement_evidence_must_match_pinned_hash(self):
        self.f.add('a')
        (self.f.reports / 'P2X7_output_retirement_application.json').write_text('{}')
        result = self.f.queue().run()
        self.assertTrue(result['global_stop']); self.assertIn('hash mismatch', result['reason'])
        self.assertEqual(self.f.calls, [])

    def test_malformed_progress_stops_before_work(self):
        self.f.add('a')
        (self.f.reports / 'full_v5_progress.jsonl').write_bytes(b'{bad}\n')
        result = self.f.queue().run()
        self.assertTrue(result['global_stop']); self.assertEqual(self.f.calls, [])

    def test_malformed_source_and_report_stop_globally(self):
        for target in ('source', 'report'):
            with self.subTest(target=target):
                f = Fixture()
                try:
                    source = f.add('a')
                    (source if target == 'source' else f.report('a')).write_text('{invalid')
                    result = f.queue().run()
                    self.assertTrue(result['global_stop']); self.assertEqual(f.calls, [])
                finally:
                    f.cleanup()

    def test_duplicate_source_record_ids_stop_globally(self):
        source = self.f.add('a'); data = json.loads(source.read_text()); data['records'] *= 2
        self.f.write(source, data)
        result = self.f.queue().run()
        self.assertTrue(result['global_stop']); self.assertIn('Duplicate source', result['reason'])

    def test_non_fixed_core_failure_is_attention_but_other_pool_runs(self):
        self.f.add('a'); self.f.add('b')
        report = json.loads(self.f.report('a').read_text())
        report['computational_failures'][0]['stage'] = 'different_failure'
        self.f.write(self.f.report('a'), report)
        result = self.f.queue().run()
        self.assertEqual(result['status'], 'needs_attention'); self.assertEqual(self.f.calls, ['b'])

    def test_source_and_producer_drift_during_recovery_stop_before_next_pool(self):
        for target in ('source', 'producer'):
            with self.subTest(target=target):
                f = Fixture()
                try:
                    source = f.add('a'); f.add('b')
                    def changed(pid):
                        result = f.recover(pid)
                        if target == 'source':
                            data = json.loads(source.read_text()); data['metadata']['changed'] = True; f.write(source, data)
                        else:
                            f.producer.write_text('# changed\n')
                        return result
                    result = f.queue(recover=changed).run()
                    self.assertTrue(result['global_stop']); self.assertEqual(f.calls, ['a'])
                finally:
                    f.cleanup()

    def test_producer_drift_between_scans_stops(self):
        self.f.save_manifest(finished=False)
        self.f.on_sleep = lambda: self.f.producer.write_text('# changed\n')
        result = self.f.queue().run()
        self.assertTrue(result['global_stop']); self.assertIn('drift', result['reason'])
        self.assertEqual(self.f.sleep_calls, [30])

    def test_main_exit_or_pid_reuse_stops_with_child_evidence(self):
        for reuse in (False, True):
            with self.subTest(reuse=reuse):
                f = Fixture()
                try:
                    f.save_manifest(finished=False)
                    def exit_main():
                        f.live_identity = {**f.identity, 'started': 'different'} if reuse else None
                    f.on_sleep = exit_main
                    result = f.queue().run()
                    self.assertTrue(result['global_stop'])
                    self.assertIn('without a finished manifest', result['reason'])
                    self.assertIn('surviving_children', result['reason'])
                    self.assertEqual(f.calls, [])
                finally:
                    f.cleanup()

    def test_main_exit_during_first_recovery_prevents_second(self):
        self.f.add('a'); self.f.add('b'); self.f.save_manifest(finished=False)
        def exit_main(pid):
            result = self.f.recover(pid); self.f.live_identity = None; return result
        result = self.f.queue(recover=exit_main).run()
        self.assertTrue(result['global_stop']); self.assertEqual(self.f.calls, ['a'])

    def test_finished_manifest_allows_exit_and_queue_draining(self):
        self.f.add('a'); self.f.add('b'); self.f.live_identity = None
        result = self.f.queue().run()
        self.assertEqual(result['status'], 'drained'); self.assertEqual(self.f.calls, ['a', 'b'])

    def test_wait_is_bounded_and_finishing_main_stops(self):
        self.f.save_manifest(finished=False)
        self.f.on_sleep = lambda: self.f.save_manifest(finished=True)
        result = self.f.queue(scan_interval=45).run()
        self.assertEqual(result['status'], 'drained'); self.assertEqual(self.f.sleep_calls, [45])
        with self.assertRaises(ValueError):
            self.f.queue(scan_interval=46)

    def test_partial_progress_tail_can_complete_on_next_scan(self):
        self.f.save_manifest(finished=False); self.f.save_events(tail=b'{')
        def finish():
            self.f.save_events(); self.f.save_manifest()
        self.f.on_sleep = finish
        self.assertEqual(self.f.queue().run()['status'], 'drained')
        self.assertEqual(len(self.f.sleep_calls), 1)

    def test_persistent_or_finished_partial_tail_stops(self):
        self.f.save_events(tail=b'{')
        self.assertTrue(self.f.queue().run()['global_stop'])
        self.f.save_manifest(finished=False); self.f.on_sleep = lambda: None
        self.assertTrue(self.f.queue().run()['global_stop'])
        self.assertEqual(len(self.f.sleep_calls), 1)

    def test_manifest_immutable_field_drift_stops(self):
        self.f.save_manifest(finished=False)
        def mutate():
            self.f.manifest['parameters']['workers'] = 99; self.f.save_manifest(False)
        self.f.on_sleep = mutate
        result = self.f.queue().run()
        self.assertTrue(result['global_stop']); self.assertIn('immutable', result['reason'])

    def test_launch_producer_must_match_original_main_manifest(self):
        self.f.add('a')
        self.f.producer.write_text('# changed after main started\n')
        result = self.f.queue().run()
        self.assertTrue(result['global_stop'])
        self.assertIn('does not match launch-pinned', result['reason'])
        self.assertEqual(self.f.calls, [])

    def test_manifest_inputs_are_resolved_only_once(self):
        self.f.add('a'); self.f.add('b')
        queue = self.f.queue()
        calls = []
        original = queue.check_source_path
        def checked(path, pid):
            calls.append((path, pid))
            return original(path, pid)
        queue.check_source_path = checked
        queue.pin_sources()
        queue.manifest(initial=True)
        self.assertEqual(len(calls), 2)
        queue.manifest(); queue.manifest()
        self.assertEqual(len(calls), 2)

    def test_exact_reviewed_builder_pair_accepted_and_recorded(self):
        self.f.add('a')
        kwargs = self.f.reviewed_compatibility()
        original_manifest = (self.f.reports / 'full_v5_manifest.json').read_bytes()
        result = self.f.queue(**kwargs).run()
        self.assertEqual(result['status'], 'drained'); self.assertEqual(self.f.calls, ['a'])
        self.assertEqual(original_manifest, (self.f.reports / 'full_v5_manifest.json').read_bytes())
        start = next(e for e in self.f.journal() if e['event'] == 'run_start')
        self.assertEqual(start['accepted_producer_compatibility']['review_sha256'], kwargs['compatibility_review']['sha256'])

    def test_wrong_before_after_builder_pair_rejected(self):
        for version in ('before', 'after'):
            with self.subTest(version=version):
                f = Fixture()
                try:
                    f.add('a'); kwargs = f.reviewed_compatibility()
                    if version == 'before':
                        f.manifest['producer_sha256'][str(f.root / 'src/build_environments.py')] = '0' * 64
                        f.save_manifest()
                    else:
                        (f.root / 'src/build_environments.py').write_bytes(b'# unreviewed change\n')
                    result = f.queue(**kwargs).run()
                    self.assertTrue(result['global_stop']); self.assertEqual(f.calls, [])
                finally:
                    f.cleanup()

    def test_changed_compatibility_review_rejected(self):
        self.f.add('a'); kwargs = self.f.reviewed_compatibility()
        (self.f.root / 'audits/review.json').write_text('{}\n')
        result = self.f.queue(**kwargs).run()
        self.assertTrue(result['global_stop']); self.assertIn('evidence hash mismatch', result['reason'])
        self.assertEqual(self.f.calls, [])

    def test_review_does_not_allow_other_dependency_mismatch(self):
        self.f.add('a'); kwargs = self.f.reviewed_compatibility()
        self.f.producer.write_bytes(b'# unrelated dependency drift\n')
        result = self.f.queue(**kwargs).run()
        self.assertTrue(result['global_stop']); self.assertEqual(self.f.calls, [])

    def test_review_drift_after_launch_stops_before_next_recovery(self):
        self.f.add('a'); self.f.add('b'); kwargs = self.f.reviewed_compatibility()
        def mutate(pid):
            result = self.f.recover(pid)
            with (self.f.root / 'audits/review.json').open('a') as handle:
                handle.write(' ')
            return result
        result = self.f.queue(recover=mutate, **kwargs).run()
        self.assertTrue(result['global_stop']); self.assertEqual(self.f.calls, ['a'])

    def test_malformed_journal_preserved_without_append(self):
        path = self.f.reports / 'alignment_recovery_queue.jsonl'; path.write_bytes(b'{truncated')
        with self.assertRaises(rq.StopQueue):
            self.f.queue().run()
        self.assertEqual(path.read_bytes(), b'{truncated')

    def test_single_flock_rejects_second_coordinator(self):
        with rq.single_lock(self.f.reports / 'alignment_recovery_queue.lock'):
            with self.assertRaises(rq.StopQueue):
                self.f.queue().run()
        self.assertFalse((self.f.reports / 'alignment_recovery_queue.jsonl').exists())

    def test_import_does_not_load_producers(self):
        import sys
        self.assertNotIn('recover_alignment', sys.modules)
        self.assertNotIn('build_environments', sys.modules)
        self.assertNotIn('rdkit', sys.modules)


if __name__ == '__main__':
    unittest.main()
