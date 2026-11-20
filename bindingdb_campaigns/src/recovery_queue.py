"""Sequential, fail-closed queue for reviewed saved alignment recovery.

Does not build ordinary pools, change source data, audit outputs, or run closure.
Only full_v5 needs_retry completion events and explicit --pool IDs are candidates.
Importing this module does not import RDKit, the builder, or recovery producers.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

VERSION = 'bindingdb-environments-v5'
SCHEMA = 'alignment-recovery-queue-v1'
POOL_RE = re.compile(r'^[A-Za-z0-9_.-]+$')
HEX_RE = re.compile(r'^[0-9a-f]{64}$')
RETIRED = frozenset({'bindingdb_patents_d630c4acab99b194', 'bindingdb_patents_574b292a07b9ca44'})
RETIREMENT_PINS = {
    'reports/P2X7_organism_merge_application.json': '1abdd8819ac341ef395f44cf9b48ee39638521a64ff80e8036a7764a7fa13f92',
    'reports/P2X7_output_retirement_application.json': '3d4d8a376e4175ddc56d1efcdeb447cea26c41075f08a49b77c2331fcb4c7681',
}
PRODUCERS = ('src/recovery_queue.py', 'src/recover_alignment.py', 'src/build_environments.py',
             'src/fragment_cache.py', 'src/ingest_curated.py', '../pilot/medchem_env/graph.py',
             '../pilot/medchem_env/series.py', '../pilot/medchem_env/runtime.py')
COMPATIBILITY_REVIEW = {
    'file': 'audits/patent/builder-default-timeout-compatibility-review.json',
    'sha256': 'a73fee45efaedfe6c6106ae95c547359463769c91be43b25873eea6b6d3ead86',
    'before_sha256': 'd0f7df9d0e71c0ba9aafd995adf92574e33e017bfff03b53efbf945eba262c59',
    'after_sha256': '2fd16c834b3c435db0d60d0860129cb3291b7fa3ca70a19a6c0859677c153484',
    'recovery_sha256': '73178cf6214b043418b71828f2875dcf2bacb98a7401c87cd4eb6fe6144d2050',
}


class StopQueue(RuntimeError):
    """Global malformed evidence, producer drift, or unsafe process state."""


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_json(path):
    try:
        raw = path.read_bytes()
        data = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise StopQueue(f'Cannot read valid JSON: {path}: {exc}') from exc
    if not isinstance(data, dict):
        raise StopQueue(f'Expected JSON object: {path}')
    return data, sha(raw)


def pool_id(value):
    if not isinstance(value, str) or not POOL_RE.fullmatch(value) or value in {'.', '..'}:
        raise StopQueue(f'Unsafe pool ID: {value!r}')
    return value


def number(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with temp.open('w') as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def single_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise StopQueue('Another recovery coordinator holds the lock') from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def process_identity(pid):
    """Read only one requested process; lstart plus command detects PID reuse."""
    result = subprocess.run(['ps', '-p', str(pid), '-o', 'pid=,ppid=,lstart=,command='],
                            capture_output=True, text=True, timeout=10, check=False)
    if result.returncode == 1 and not result.stdout.strip():
        return None
    if result.returncode != 0:
        raise StopQueue(f'ps failed for PID {pid}: {result.stderr.strip()}')
    parts = result.stdout.strip().split(None, 7)
    if len(parts) != 8 or int(parts[0]) != pid:
        raise StopQueue(f'Unrecognized ps identity for PID {pid}')
    return {'pid': pid, 'ppid': int(parts[1]), 'started': ' '.join(parts[2:7]), 'command': parts[7]}


def child_identities(pid):
    result = subprocess.run(['pgrep', '-P', str(pid)], capture_output=True, text=True,
                            timeout=10, check=False)
    if result.returncode not in {0, 1}:
        raise StopQueue('Unable to inspect main-build children')
    children = []
    for word in result.stdout.split():
        identity = process_identity(int(word))
        if identity:
            children.append(identity)
    return children


class Queue:
    def __init__(self, root, main_pid, explicit=(), scan_interval=30, *, recover=None,
                 probe=process_identity, children=child_identities, sleep=time.sleep,
                 producer_names=PRODUCERS, retirement_pins=RETIREMENT_PINS,
                 compatibility_review=COMPATIBILITY_REVIEW):
        self.root = Path(root).resolve()
        self.main_pid = main_pid
        self.explicit = tuple(dict.fromkeys(pool_id(x) for x in explicit))
        if not number(scan_interval) or not 0 < scan_interval <= 45:
            raise ValueError('scan_interval must be >0 and <=45 seconds')
        self.scan_interval = scan_interval
        self.recover = recover
        self.probe, self.children, self.sleep = probe, children, sleep
        self.producer_names = tuple(producer_names)
        self.retirement_pins = dict(retirement_pins)
        self.compatibility_spec = dict(compatibility_review) if compatibility_review else None
        self.compatibility = None
        self.accepted_compatibility = None
        self.reports = self.root / 'reports'
        self.manifest_path = self.reports / 'full_v5_manifest.json'
        self.progress_path = self.reports / 'full_v5_progress.jsonl'
        self.journal_path = self.reports / 'alignment_recovery_queue.jsonl'
        self.status_path = self.reports / 'alignment_recovery_queue_status.json'
        self.run_id = uuid.uuid4().hex
        self.states, self.attempts = {}, {}
        self.partial_tail = None
        self.pins = {}
        self.initial_identity = None
        self.initial_children = []
        self._journal = None

    def emit(self, event, **fields):
        item = {'schema': SCHEMA, 'run_id': self.run_id, 'time_unix': time.time(), 'event': event, **fields}
        raw = (json.dumps(item, sort_keys=True, allow_nan=False) + '\n').encode()
        self._journal.write(raw)
        self._journal.flush()
        os.fsync(self._journal.fileno())
        return item

    def load_journal(self):
        if not self.journal_path.exists():
            return
        raw = self.journal_path.read_bytes()
        if raw and not raw.endswith(b'\n'):
            raise StopQueue('Incomplete durable queue journal; manual review required')
        for line in raw.splitlines():
            try:
                item = json.loads(line)
            except ValueError as exc:
                raise StopQueue('Malformed durable queue journal') from exc
            if (not isinstance(item, dict) or item.get('schema') != SCHEMA
                    or item.get('event') not in {'run_start', 'candidate_state', 'attempt_start',
                                                 'recovery_result', 'status', 'run_stop'}
                    or not isinstance(item.get('run_id'), str) or not item['run_id']
                    or not number(item.get('time_unix'))):
                raise StopQueue('Invalid durable queue journal schema')
            if item['event'] == 'attempt_start':
                key = (pool_id(item.get('pool_id')), item.get('input_sha256'))
                if not isinstance(key[1], str) or not HEX_RE.fullmatch(key[1]) or key in self.attempts:
                    raise StopQueue('Invalid or duplicate attempt_start in queue journal')
                self.attempts[key] = item

    def pin_sources(self):
        for name in (*self.producer_names, *self.retirement_pins):
            path = (self.root / name).resolve()
            try:
                digest = sha(path.read_bytes())
            except OSError as exc:
                raise StopQueue(f'Missing pinned dependency: {name}') from exc
            if name in self.retirement_pins and digest != self.retirement_pins[name]:
                raise StopQueue(f'Reviewed retirement evidence hash mismatch: {name}')
            self.pins[str(path)] = digest
        merge, _ = read_json(self.root / 'reports/P2X7_organism_merge_application.json')
        retirement, _ = read_json(self.root / 'reports/P2X7_output_retirement_application.json')
        if (merge.get('status') != 'complete' or merge.get('mode') != 'apply'
                or set(merge.get('old_pool_ids', [])) != RETIRED
                or merge.get('new_pool_id') != 'bindingdb_patents_fd48421a065e147c'
                or retirement.get('status') != 'complete'
                or retirement.get('merge_spec_sha256') != merge.get('spec_sha256')
                or not isinstance(retirement.get('entries'), list)):
            raise StopQueue('Retired-pool evidence is inconsistent')
        if self.compatibility_spec:
            spec = self.compatibility_spec
            path = self.root / spec['file']
            review, digest = read_json(path)
            if digest != spec['sha256']:
                raise StopQueue('Reviewed builder compatibility evidence hash mismatch')
            if (review.get('schema_version') != '1.0' or review.get('verdict') != 'PASS'
                    or any(review.get(key) != spec[key] for key in ('before_sha256', 'after_sha256', 'recovery_sha256'))
                    or review.get('builder_file') != str(self.root / 'src/build_environments.py')
                    or review.get('recovery_file') != 'src/recover_alignment.py'
                    or review.get('default_filter_timeout_budgets_seconds') != [10, 60, 180]
                    or not review.get('checks') or not isinstance(review['checks'], dict)
                    or any(value is not True for value in review['checks'].values())
                    or review.get('reviewed_files_stable_during_check') is not True
                    or self.pins.get(str(self.root / 'src/recover_alignment.py')) != review['recovery_sha256']):
                raise StopQueue('Builder compatibility review is outside its exact approved scope')
            self.pins[str(path.resolve())] = digest
            for version in ('before', 'after'):
                expected = review[version + '_sha256']
                name = 'reports/retry_history/producer_sources/build_environments__' + expected + '.py'
                archived = self.root / name
                if review.get(version + '_archived_file') != name or sha(archived.read_bytes()) != expected:
                    raise StopQueue('Builder compatibility archive does not match reviewed bytes')
                self.pins[str(archived.resolve())] = expected
            self.compatibility = review

    def check_pins(self):
        for filename, expected in self.pins.items():
            try:
                actual = sha(Path(filename).read_bytes())
            except OSError as exc:
                raise StopQueue(f'Pinned dependency disappeared: {filename}') from exc
            if actual != expected:
                raise StopQueue(f'Producer or retirement-evidence drift: {filename}')

    def manifest(self, initial=False):
        value, digest = read_json(self.manifest_path)
        if (value.get('builder_version') != VERSION or not number(value.get('started_at'))
                or not isinstance(value.get('inputs'), list)
                or not isinstance(value.get('parameters'), dict)
                or value['parameters'].get('run_name') != 'full_v5'
                or not isinstance(value.get('producer_sha256'), dict)
                or not isinstance(value.get('software'), dict)):
            raise StopQueue('Invalid full_v5 manifest')
        fixed = {k: v for k, v in value.items() if k not in {'finished_at', 'statuses', 'unresolved'}}
        if initial:
            by_id = {}
            for name in value['inputs']:
                if not isinstance(name, str):
                    raise StopQueue('Invalid manifest input path')
                path = Path(name).resolve()
                pid = pool_id(path.stem)
                self.check_source_path(path, pid)
                if pid in by_id:
                    raise StopQueue('Duplicate pool ID in main manifest')
                by_id[pid] = path
            if not value['producer_sha256']:
                raise StopQueue('Main manifest has no producer hashes')
            for name, expected in value['producer_sha256'].items():
                if not isinstance(name, str) or not isinstance(expected, str) or not HEX_RE.fullmatch(expected):
                    raise StopQueue('Malformed main-manifest producer hash')
                actual = self.pins.get(str(Path(name).resolve()))
                if actual is None or actual != expected:
                    review = self.compatibility
                    # The original compact manifest serialization is reproducible after
                    # removing only main's documented completion fields. Its old hash stays intact.
                    reviewed_manifest = sha(json.dumps(fixed, separators=(',', ':'), allow_nan=False).encode())
                    if not (review and str(Path(name).resolve()) == review['builder_file']
                            and expected == review['before_sha256'] and actual == review['after_sha256']
                            and reviewed_manifest == review.get('manifest_sha256')):
                        raise StopQueue(f'Main-manifest producer does not match launch-pinned dependency: {name}; '
                                        f'main={expected}; launch={actual}')
                    self.accepted_compatibility = {
                        'producer': name, 'main_sha256': expected, 'launch_sha256': actual,
                        'review_file': self.compatibility_spec['file'], 'review_sha256': self.compatibility_spec['sha256'],
                        'scope': 'Exact reviewed builder pair and default timeout sequence [10,60,180] only; original main manifest preserved.',
                    }
            self.manifest_fixed = fixed
            self.manifest_inputs = by_id
        elif fixed != self.manifest_fixed:
            raise StopQueue('Main manifest identity or immutable fields changed')
        if 'finished_at' in value:
            if (not number(value['finished_at']) or value['finished_at'] < value['started_at']
                    or not isinstance(value.get('statuses'), dict) or not isinstance(value.get('unresolved'), list)
                    or any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in value['statuses'].values())
                    or sum(value['statuses'].values()) != len(value['inputs'])):
                raise StopQueue('Malformed finished main manifest')
        return value, digest

    def check_source_path(self, path, pid):
        allowed = {(self.root / 'data/pools').resolve(), (self.root / 'data/curated_pools').resolve()}
        if path.parent not in allowed or path.name != pid + '.json':
            raise StopQueue(f'Unexpected source path for {pid}: {path}')

    def check_main(self, manifest):
        if 'finished_at' in manifest:
            return
        current = self.probe(self.main_pid)
        if current == self.initial_identity and current is not None:
            return
        # The main may have just atomically published its final manifest.
        latest, _ = self.manifest()
        if 'finished_at' in latest:
            return
        survivors = [p for p in self.initial_children if self.probe(p['pid']) == p]
        raise StopQueue('Main process exited or identity changed without a finished manifest; '
                        f'initial={self.initial_identity!r}; current={current!r}; surviving_children={survivors!r}')

    def progress(self, finished):
        try:
            raw = self.progress_path.read_bytes()
        except OSError as exc:
            raise StopQueue('Missing main progress journal') from exc
        complete, separator, tail = raw.rpartition(b'\n')
        if not separator:
            complete, tail = b'', raw
        if tail:
            marker = sha(raw)
            if finished or marker == self.partial_tail:
                raise StopQueue('Persistent incomplete main-progress record; manual review required')
            self.partial_tail = marker
        else:
            self.partial_tail = None
        candidates = {}
        for index, line in enumerate(complete.splitlines(), 1):
            try:
                item = json.loads(line)
            except ValueError as exc:
                raise StopQueue(f'Malformed main progress JSON at line {index}') from exc
            if not isinstance(item, dict) or item.get('status') not in {'complete', 'needs_retry', 'error'}:
                raise StopQueue(f'Malformed main progress schema at line {index}')
            if item['status'] == 'error':
                if not isinstance(item.get('input'), str) or not isinstance(item.get('error'), str):
                    raise StopQueue(f'Malformed error event at line {index}')
                continue
            pid = pool_id(item.get('pool_id'))
            if (pid not in self.manifest_inputs or not number(item.get('seconds')) or item['seconds'] < 0
                    or any(not isinstance(item.get(k), int) or isinstance(item[k], bool) or item[k] < 0
                           for k in ('environments', 'nodes'))):
                raise StopQueue(f'Malformed completion event at line {index}')
            if item['status'] == 'needs_retry':
                candidates[pid] = {**item, 'line': index}
        return candidates

    def state(self, pid, state, **details):
        value = {'pool_id': pid, 'state': state, **details}
        if self.states.get(pid) != value:
            self.states[pid] = value
            self.emit('candidate_state', **value)
        return value

    def attention(self, pid, reason, **details):
        return self.state(pid, 'needs_attention', reason=reason, **details)

    def candidate(self, pid, event=None):
        report_path = self.reports / 'pool_builds' / (pid + '.json')
        if pid in RETIRED:
            possible = [self.root / d / (pid + '.json') for d in ('data/pools', 'data/curated_pools')]
            if report_path.exists() or any(path.exists() for path in possible):
                return self.attention(pid, 'Retired input or report has reappeared')
            return self.state(pid, 'retired', evidence_sha256=self.retirement_pins)
        if not report_path.exists():
            return self.attention(pid, 'Current build report is missing')
        report, report_sha = read_json(report_path)
        if (report.get('pool_id') != pid or not isinstance(report.get('input_file'), str)
                or not isinstance(report.get('input_sha256'), str) or not HEX_RE.fullmatch(report['input_sha256'])
                or report.get('status') not in {'complete', 'needs_retry'}
                or not number(report.get('seconds')) or report['seconds'] < 0
                or not isinstance(report.get('environments'), list)
                or not isinstance(report.get('computational_failures'), list)):
            raise StopQueue(f'Malformed current build report for {pid}')
        for env in report['environments']:
            if not isinstance(env, dict) or not isinstance(env.get('nodes'), int) or isinstance(env['nodes'], bool) or env['nodes'] < 0:
                raise StopQueue(f'Malformed environment list for {pid}')
        path = (self.root / report['input_file']).resolve()
        self.check_source_path(path, pid)
        if not path.exists():
            return self.attention(pid, 'Current source input is missing', report_sha256=report_sha)
        source, input_sha = read_json(path)
        if (source.get('pool_id') != pid or not isinstance(source.get('records'), list)
                or not isinstance(source.get('metadata'), dict) or not isinstance(source.get('source'), str)):
            raise StopQueue(f'Malformed source pool {pid}')
        ids = []
        for row in source['records']:
            if not isinstance(row, dict) or not isinstance(row.get('id'), str) or not row['id']:
                raise StopQueue(f'Malformed source record in {pid}')
            ids.append(row['id'])
        if len(ids) != len(set(ids)):
            raise StopQueue(f'Duplicate source record IDs in {pid}')
        evidence = {'input_sha256': input_sha, 'report_sha256': report_sha,
                    'input_file': str(path.relative_to(self.root)), 'origin': 'explicit' if pid in self.explicit else 'full_v5',
                    'progress_line': event.get('line') if event else None}
        if report.get('builder_version') != VERSION:
            return self.attention(pid, 'Current report is not v5', **evidence)
        if report['input_sha256'] != input_sha:
            return self.attention(pid, 'Current input does not match completed report', **evidence)
        recovery = report.get('alignment_recovery')
        if recovery is not None and (not isinstance(recovery, dict) or recovery.get('verification_status') not in {'passed', 'failed', 'in_progress'}):
            raise StopQueue(f'Malformed alignment recovery metadata for {pid}')
        if report['status'] == 'complete':
            if report['computational_failures'] or recovery is not None and recovery['verification_status'] != 'passed':
                return self.attention(pid, 'Complete report has unresolved failure or recovery metadata', **evidence)
            return self.state(pid, 'already_complete', **evidence)
        if recovery is not None:
            return self.attention(pid, 'Previous recovery requires manual review: ' + recovery['verification_status'], **evidence)
        if (pid, input_sha) in self.attempts:
            return self.attention(pid, 'Recovery already attempted for this source hash; no automatic reattempt', **evidence)
        failures = report['computational_failures']
        if not failures:
            return self.attention(pid, 'needs_retry report has no computational failures', **evidence)
        for failure in failures:
            if not isinstance(failure, dict) or not isinstance(failure.get('stage'), str):
                raise StopQueue(f'Malformed computational failure in {pid}')
        if any(f['stage'] != 'fixed_core_decomposition' for f in failures):
            return self.attention(pid, 'Failure is outside reviewed fixed-core recovery scope', **evidence)
        if any(not isinstance(f.get('source_series'), str) or not isinstance(f.get('component'), int)
               or isinstance(f['component'], bool) or f['component'] < 0
               or not isinstance(f.get('core_smarts'), str) or not f['core_smarts'] for f in failures):
            raise StopQueue(f'Malformed fixed-core failure in {pid}')
        if pid not in self.explicit:
            if event is None or (event['seconds'] != report['seconds']
                    or event['environments'] != len(report['environments'])
                    or event['nodes'] != sum(e['nodes'] for e in report['environments'])
                    or report_path.stat().st_mtime < self.manifest_fixed['started_at']):
                return self.attention(pid, 'Current ordinary report is not the recorded full_v5 completion; use reviewed explicit queue', **evidence)
        return self.state(pid, 'eligible', **evidence)

    def attempt(self, candidate, event):
        pid = candidate['pool_id']
        self.check_pins()
        manifest, _ = self.manifest()
        self.check_main(manifest)
        fresh = self.candidate(pid, event)
        if fresh != candidate:
            return
        # Durable reservation precedes any import with recovery-side effects.
        key = (pid, candidate['input_sha256'])
        self.attempts[key] = self.emit('attempt_start', **candidate)
        try:
            if self.recover is None:
                from recover_alignment import recover
                self.recover = recover
            result = self.recover(pid)
        except Exception as exc:
            result = {'pool_id': pid, 'status': 'exception', 'error': repr(exc)}
        self.emit('recovery_result', pool_id=pid, input_sha256=key[1],
                  result={k: v for k, v in result.items() if k != 'evidence'} if isinstance(result, dict) else repr(result))
        self.check_pins()
        self.manifest()
        updated = self.candidate(pid, event)
        if updated.get('input_sha256') != key[1]:
            raise StopQueue(f'Source input changed during recovery: {pid}')
        path = self.reports / 'pool_builds' / (pid + '.json')
        report, digest = read_json(path)
        if (not isinstance(result, dict) or result.get('pool_id') != pid or result.get('status') != 'complete'
                or result.get('report_sha256') != digest
                or report.get('alignment_recovery', {}).get('verification_status') != 'passed'
                or updated['state'] != 'already_complete'):
            self.attention(pid, 'Recovery did not return a matching verified complete report',
                           input_sha256=key[1], report_sha256=digest)

    def snapshot(self, state, **details):
        value = {'schema': SCHEMA, 'run_id': self.run_id, 'updated_at_unix': time.time(), 'status': state,
                 'main_identity': self.initial_identity, 'candidate_states': list(self.states.values()),
                 'attempted_source_hashes_total': len(self.attempts),
                 'limitation': 'Queue state only; not corpus completion, source validation, or independent graph audit.', **details}
        write_json(self.status_path, value)
        self.emit('status', status=state, **details)
        return value

    def run(self):
        with single_lock(self.reports / 'alignment_recovery_queue.lock'):
            # A malformed journal is left untouched, rather than appending behind corruption.
            self.load_journal()
            self.reports.mkdir(parents=True, exist_ok=True)
            with self.journal_path.open('ab') as journal:
                self._journal = journal
                try:
                    self.pin_sources()
                    manifest, digest = self.manifest(initial=True)
                    self.initial_identity = self.probe(self.main_pid)
                    if self.initial_identity is not None:
                        command = self.initial_identity['command']
                        if 'build_environments.py' not in command or not re.search(r'--run-name(?:=|\s+)full_v5(?:\s|$)', command):
                            raise StopQueue('Requested main PID is not the full_v5 builder')
                        self.initial_children = self.children(self.main_pid)
                    elif 'finished_at' not in manifest:
                        raise StopQueue('Main PID is absent and main manifest is unfinished')
                    self.emit('run_start', main_identity=self.initial_identity, initial_children=self.initial_children,
                              producer_and_evidence_sha256=self.pins, main_manifest_sha256=digest,
                              main_manifest_producer_sha256=manifest['producer_sha256'], explicit_pools=self.explicit,
                              scan_interval_seconds=self.scan_interval,
                              accepted_producer_compatibility=self.accepted_compatibility)
                    while True:
                        self.check_pins()
                        manifest, digest = self.manifest()
                        self.check_main(manifest)
                        events = self.progress('finished_at' in manifest)
                        ordered = dict.fromkeys((*self.explicit, *events))
                        eligible = []
                        for pid in ordered:
                            candidate = self.candidate(pid, events.get(pid))
                            if candidate['state'] == 'eligible':
                                eligible.append(candidate)
                        if eligible:
                            # Exactly one synchronous recovery at a time; rescan all evidence afterwards.
                            self.attempt(eligible[0], events.get(eligible[0]['pool_id']))
                            self.snapshot('running', main_manifest_sha256=digest)
                            continue
                        if 'finished_at' in manifest:
                            attention = any(v['state'] == 'needs_attention' for v in self.states.values())
                            return self.snapshot('needs_attention' if attention else 'drained',
                                                 reason='Finished main manifest and no eligible candidates remain',
                                                 main_manifest_sha256=digest)
                        self.snapshot('waiting', main_manifest_sha256=digest)
                        self.sleep(self.scan_interval)
                except (StopQueue, OSError, ValueError, KeyError, TypeError) as exc:
                    return self.snapshot('needs_attention', reason=str(exc), global_stop=True)
                finally:
                    self.emit('run_stop')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main-pid', type=int, required=True)
    parser.add_argument('--pool', action='append', default=[])
    parser.add_argument('--scan-interval', type=float, default=30)
    args = parser.parse_args(argv)
    if args.main_pid <= 0:
        parser.error('--main-pid must be positive')
    root = Path(__file__).resolve().parents[1]
    try:
        result = Queue(root, args.main_pid, args.pool, args.scan_interval).run()
    except (StopQueue, OSError, ValueError) as exc:
        print(json.dumps({'status': 'needs_attention', 'error': str(exc)}), flush=True)
        return 2
    print(json.dumps({k: v for k, v in result.items() if k != 'candidate_states'}, sort_keys=True), flush=True)
    return 0 if result['status'] == 'drained' else 2


if __name__ == '__main__':
    sys.exit(main())
