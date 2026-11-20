"""One selected saved fixed-core retry from a fully pinned failure set.

Unselected failures stay verbatim in the staged report. Each invocation is one
independent proposal against its pinned original report; proposals are not merged
or published here. The original single-failure tool remains frozen.

This is not a publisher or an admission tool. It never calls builder.process,
reconstructs raw chemistry, changes a core, or revisits successful candidates.
The reviewed Greedy factory and emitter functions are extracted unchanged from
pinned sources. The worker has one 600-second RDKit attempt and a 900-second
process deadline. All proposed results need separate review and full auditing.
"""
from __future__ import annotations

import argparse
import ast
import copy
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import signal
import subprocess
import sys
import time
import types

SCHEMA = 'selected-saved-candidate-retry-pins/v1'
VERSION = 'bindingdb-environments-v5'
RDKIT_SECONDS = 600
WALL_SECONDS = 900
REAP_SECONDS = 5
CAMPAIGN = 'bindingdb_campaigns'
STAGING = CAMPAIGN + '/staging/selected_candidate_retry'
METHOD = 'selected-saved-fixed-core-greedy-single-600s-additive/v1'
ROLES = {'script', 'builder', 'recovery', 'graph', 'series', 'runtime',
         'fragment_cache', 'ingest_curated'}
LIMITATIONS = [
    'Staged proposal only; no production publication or independent chemical/source audit.',
    'Preserves prior successful environments; additive recovery can retain fallback views a fresh run would skip.',
    'No maximal alignment, complete graph, historical campaign order, or source accuracy claim.',
    'Endpoint measurements and source identities are copied unchanged from this pool only.',
    'A selected-candidate success does not clear any other pinned failure; independent staged proposals cannot be blindly combined.',
    'Before/after pins detect observed drift, not transient change-and-revert or worker quiescence.',
]


class RetryError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise RetryError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(obj):
    return sha(encoded(obj))


def read_json(raw):
    def pairs(items):
        out = {}
        for key, value in items:
            require(key not in out, 'Duplicate JSON key: ' + key)
            out[key] = value
        return out
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(RetryError('Nonfinite JSON: ' + x)))


def stable_read(path):
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    fields = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
    require(tuple(getattr(before, f) for f in fields) == tuple(getattr(after, f) for f in fields),
            'Read-raced file: ' + str(path))
    require(len(raw) == after.st_size, 'Incomplete file read: ' + str(path))
    return raw


def secure(root, relative):
    require(isinstance(relative, str) and relative != '', 'Empty/non-string path')
    rel = PurePosixPath(relative)
    require(not rel.is_absolute() and '..' not in rel.parts and str(rel) == relative,
            'Unsafe/noncanonical path: ' + relative)
    path = root.joinpath(*rel.parts)
    for parent in [path, *path.parents]:
        if parent == root:
            break
        require(not parent.is_symlink(), 'Symlink forbidden: ' + str(parent))
    require(path.resolve().is_relative_to(root), 'Path escape: ' + relative)
    return path


def write_new(stage, relative, obj):
    path = secure(stage, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as out:
        out.write(encoded(obj) + b'\n')
    return path


def components(graph):
    ids = [n['id'] for n in graph['nodes']]
    require(len(ids) == len(set(ids)), 'Duplicate normalized node ID')
    adj = {n: set() for n in ids}
    for e in graph['edges']:
        require(e['source'] in adj and e['target'] in adj, 'Unknown raw edge endpoint')
        adj[e['source']].add(e['target']); adj[e['target']].add(e['source'])
    unseen = set(ids); result = []
    while unseen:
        seed = min(unseen); todo = [seed]; unseen.remove(seed); found = []
        while todo:
            node = todo.pop(); found.append(node)
            for other in sorted(adj[node] & unseen):
                unseen.remove(other); todo.append(other)
        result.append(sorted(found))
    return sorted(result, key=lambda x: (-len(x), x[0]))


def subgraph(graph, ids):
    keep = set(ids)
    return {**{k: copy.deepcopy(v) for k, v in graph.items() if k not in ('nodes', 'edges', 'metrics')},
            'nodes': [copy.deepcopy(n) for n in graph['nodes'] if n['id'] in keep],
            'edges': [copy.deepcopy(e) for e in graph['edges'] if e['source'] in keep and e['target'] in keep]}


def load_pins(root, path, expected):
    raw = stable_read(path)
    require(sha(raw) == expected, 'Pins manifest hash mismatch')
    pins = read_json(raw)
    require(pins['schema'] == SCHEMA and pins['builder_version'] == VERSION, 'Incompatible pin schema/version')
    require(set(pins['producers']) == ROLES, 'Producer roles incomplete/unknown')
    require(pins['rdkit_timeout_seconds'] == RDKIT_SECONDS and pins['wall_timeout_seconds'] == WALL_SECONDS,
            'Only the reviewed 600/900-second budgets are supported')
    require(pins['pool_id'].startswith('bindingdb_patents_'), 'Unsupported pool ID')
    for rel in [pins['report_file'], pins['input_file'], pins['raw_graph_file'], *pins['producers'].values(),
                *pins['existing_environment_files']]:
        secure(root, rel)
        require(rel in pins['files'], 'Required file has no pin: ' + rel)
    return pins


def verify(root, pins):
    """Read-only pin checks plus exact physical output inventory for this pool."""
    for rel, expected in pins['files'].items():
        raw = stable_read(secure(root, rel))
        require(sha(raw) == expected['sha256'] and len(raw) == expected['bytes'], 'Pin drift: ' + rel)
    envdir = secure(root, CAMPAIGN + '/environments')
    actual = sorted(str(p.relative_to(root)) for p in envdir.glob(pins['pool_id'] + '__*.json'))
    require(actual == sorted(pins['existing_environment_files']), 'Existing output path-set drift')
    require(sys.version.split()[0] == pins['software']['python'], 'Python version drift')
    require(str(Path(sys.executable).resolve()) == pins['software']['python_executable'], 'Python executable drift')
    for name in ('rdkit', 'networkx'):
        require(importlib.metadata.version(name) == pins['software'][name], name + ' version drift')


def context(root, pins):
    """Recover one selected failed GLOBAL candidate and bind the entire failure set."""
    report = read_json(stable_read(secure(root, pins['report_file'])))
    pool = read_json(stable_read(secure(root, pins['input_file'])))
    graph = read_json(gzip.decompress(stable_read(secure(root, pins['raw_graph_file']))))
    candidate = pins['candidate']
    require(report['pool_id'] == pool['pool_id'] == pins['pool_id'], 'Pool identity mismatch')
    require(report['status'] == 'needs_retry' and report['builder_version'] == VERSION, 'Not a current retry report')
    require(CAMPAIGN + '/' + report['input_file'] == pins['input_file'], 'Source path changed')
    require(report['input_sha256'] == pins['files'][pins['input_file']]['sha256'], 'Source/report pin mismatch')
    require(report['alignment_recovery']['verification_status'] == 'failed', 'Expected prior failed recovery')
    failures = pins['failure_set']
    require(isinstance(failures, list) and bool(failures)
            and report['computational_failures'] == failures, 'Failed-candidate set changed')
    require(all(isinstance(f, dict) and f.get('stage') == 'fixed_core_decomposition'
                and type(f.get('component')) is int and f['component'] >= 0
                and isinstance(f.get('source_series'), str) and bool(f['source_series'])
                and isinstance(f.get('core_smarts'), str) and bool(f['core_smarts'])
                for f in failures), 'Failed-candidate set has an unsupported failure')
    identities = [(f['source_series'], f['component'], f['core_smarts']) for f in failures]
    require(len(identities) == len(set(identities)), 'Duplicate failed-candidate identity')
    index = candidate['failure_index']
    require(type(index) is int and 0 <= index < len(failures), 'Invalid selected failure index')
    require(failures[index] == candidate['failure'], 'Selected failure does not match pinned failure set')
    failure = candidate['failure']
    require(digest(graph) == pins['raw_graph_canonical_sha256'], 'Raw graph canonical identity changed')
    ids = components(graph)[failure['component']]
    require(ids == candidate['node_ids'], 'Candidate membership/order changed')
    require(sha(json.dumps(ids).encode()) == candidate['sorted_node_ids_sha256'], 'Candidate ID pin mismatch')
    local = subgraph(graph, ids)
    require(digest(local['edges']) == candidate['raw_edges_sha256'], 'Candidate raw edges changed')
    require(len(local['nodes']) == candidate['node_count'] and len(local['edges']) == candidate['edge_count'],
            'Candidate counts changed')
    matches = [a for a in report['series_attempts'] if a['source_series'] == failure['source_series']
               and a['component'] == failure['component'] and a['core_smarts'] == failure['core_smarts']]
    require(matches == [candidate['prior_attempt']], 'Prior candidate strategy/proposal changed')
    require(not matches[0]['proposal'].get('fallback') and matches[0]['nodes'] == len(ids)
            and matches[0]['matching_strategy'] == 'Greedy' and 'error' in matches[0], 'Not the saved failed global Greedy core')
    summaries = report['environments']
    require({a['source_series'] for a in report['series_attempts']} == {failure['source_series']},
            'This narrow recovery requires one source-series context')
    require(len(summaries) == pins['existing_environment_count'], 'Existing summary count changed')
    require(sorted(CAMPAIGN + '/' + e['file'] for e in summaries) == sorted(pins['existing_environment_files']),
            'Report/output inventory mismatch')
    require(len({e['environment_id'] for e in summaries}) == len(summaries), 'Duplicate existing environment ID')
    rows = {r['id']: r for r in pool['records']}
    require(len(rows) == len(pool['records']), 'Duplicate original source record ID')
    for node in graph['nodes']:
        for row in node['measurement']['source_records']:
            require(rows.get(row['id']) == row, 'Raw graph source record differs from this pool')
    return {'report': report, 'pool': pool, 'graph': graph, 'local': local, 'candidate': candidate}


def extracted(path, names, namespace):
    """Compile selected original function ASTs unchanged; skip all module imports/side effects."""
    tree = ast.parse(stable_read(path), filename=str(path))
    functions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    require(sorted(n.name for n in functions) == sorted(names), 'Frozen helper definition missing/duplicated')
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path) + ' [unchanged selected functions]', 'exec'), namespace)
    return namespace


def evidence(pins, pins_hash):
    return {'method': METHOD, 'pins_sha256': pins_hash, 'prior_report_sha256': pins['files'][pins['report_file']]['sha256'],
            'candidate_identity': {k: pins['candidate'][k] for k in ('node_count', 'edge_count', 'sorted_node_ids_sha256', 'raw_edges_sha256')},
            'selected_failure_index': pins['candidate']['failure_index'],
            'selected_failure': copy.deepcopy(pins['candidate']['failure']),
            'original_failure_set': copy.deepcopy(pins['failure_set']),
            'original_failure_set_sha256': digest(pins['failure_set']),
            'rdkit_timeout_seconds': RDKIT_SECONDS, 'wall_timeout_seconds': WALL_SECONDS,
            'matching_strategy': 'Greedy', 'publication_status': 'staged_unreviewed', 'limitations': LIMITATIONS}


def assert_filtered(ctx, filtered):
    local = ctx['local']; expected_nodes = {n['id']: n for n in local['nodes']}
    require(len(filtered['nodes']) == len({n['id'] for n in filtered['nodes']}), 'Duplicate filtered node')
    for node in filtered['nodes']:
        require(expected_nodes.get(node['id']) == node, 'Filtered node/source measurement changed')
    original = {(e['source'], e['target']): e for e in local['edges']}
    require(len(original) == len(local['edges']), 'Duplicate candidate raw edge')
    seen = set(); keep = {n['id'] for n in filtered['nodes']}
    for edge in filtered['edges']:
        key = (edge['source'], edge['target'])
        require(key in original and key not in seen and set(key) <= keep, 'New/duplicate filtered edge')
        seen.add(key); old = original[key]; clean = copy.deepcopy(edge)
        require('series_edit' in clean, 'Missing strict series witness')
        clean.pop('series_edit')
        if 'witnesses' in old['edit']:
            require(all(w in old['edit']['witnesses'] for w in clean['edit'].get('witnesses', [])), 'New chemical witness')
            clean['edit']['witnesses'] = old['edit']['witnesses']
        require(clean == old, 'Changed raw edge semantics')
    require(filtered['rules'] == local['rules'], 'Graph rules changed')
    audit = filtered['series_audit']
    require(audit['core_smarts'] == ctx['candidate']['failure']['core_smarts'], 'Core changed')
    require(audit['candidate_nodes'] == len(local['nodes']) and audit['candidate_edges'] == len(local['edges']),
            'Decomposition candidate changed')


def chemical_worker(root, stage, pins, pins_hash):
    """Only invoked by the explicit --run subprocess, never by preflight/tests."""
    verify(root, pins); ctx = context(root, pins)
    sys.path.insert(0, str(secure(root, 'pilot')))
    import networkx as nx
    import rdkit
    from medchem_env.graph import graph_metrics
    from medchem_env.runtime import MeasuredPool
    require(rdkit.__version__ == pins['software']['rdkit_runtime'], 'Imported RDKit version drift')
    for role, module_name in [('graph', 'medchem_env.graph'), ('runtime', 'medchem_env.runtime')]:
        require(Path(sys.modules[module_name].__file__).resolve() == secure(root, pins['producers'][role]),
                'Unexpected imported module location')
    namespace = {'builder': types.SimpleNamespace(ROOT=secure(root, CAMPAIGN)), 'types': types, 'sha': sha}
    extracted(secure(root, pins['producers']['recovery']), ['greedy_module'], namespace)
    module, implementation = namespace['greedy_module']()
    require(implementation['frozen_series_sha256'] == pins['files'][pins['producers']['series']]['sha256']
            and implementation['derived_series_sha256'] == pins['derived_greedy_sha256'], 'Greedy derivation drift')
    started = time.monotonic(); failure = ctx['candidate']['failure']
    # Exactly one attempt; its entire filtering/emission is also inside the parent wall deadline.
    filtered = module.filter_series(ctx['local'], failure['core_smarts'], node_ids=ctx['candidate']['node_ids'],
        compute_metrics=False, timeout_seconds=RDKIT_SECONDS, series_name=pins['pool_id'] + ':' + failure['source_series'])
    assert_filtered(ctx, filtered)
    ev = evidence(pins, pins_hash)
    filtered['series_audit']['matching_strategy'] = 'Greedy'
    filtered['series_audit']['candidate_only_retry'] = ev
    write_new(stage, 'filtered_candidate.json', filtered)
    outputs = []

    def staged_save(path, payload):
        expected = stage / 'environments' / (payload['environment_id'] + '.json')
        require(path == expected and payload['environment_id'].startswith(pins['pool_id'] + '__'), 'Emitter output escaped stage')
        write_new(stage, str(path.relative_to(stage)), payload)

    ns = {'copy': copy, 'hashlib': hashlib, 'json': json, 'nx': nx, 'graph_metrics': graph_metrics,
          'MeasuredPool': MeasuredPool, 'VERSION': VERSION, 'ROOT': stage, 'save': staged_save}
    extracted(secure(root, pins['producers']['builder']), ['subgraph', 'connected', 'emit'], ns)
    for ids in ns['connected'](filtered):
        if len(ids) >= 2:
            outputs.append(ns['emit'](ctx['pool'], filtered, ids, ctx['candidate']['prior_attempt']['proposal'],
                                      failure['source_series'], len(outputs)))
    verify(root, pins)
    write_new(stage, 'worker_result.json', {'status': 'success', 'method': METHOD, 'seconds': time.monotonic() - started,
        'pins_sha256': pins_hash, 'implementation': implementation, 'environments': outputs,
        'files': {str(p.relative_to(stage)): sha(stable_read(p)) for p in [stage / 'filtered_candidate.json',
                  *sorted((stage / 'environments').glob('*.json'))]}})


def bounded_subprocess(command, stage, *, timeout=WALL_SECONDS):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    with (stage / 'worker.log').open('xb') as log:
        proc = subprocess.Popen(command, cwd=stage, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
            return {'status': 'exited', 'returncode': code, 'pid': proc.pid}
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=REAP_SECONDS)
            return {'status': 'wall_timeout', 'returncode': proc.returncode, 'pid': proc.pid,
                    'deadline_seconds': timeout, 'kill': 'SIGKILL process group', 'reaped': True}
        except BaseException:
            # An interrupted controller must not leave its computational child running.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=REAP_SECONDS)
            raise


def reconcile(root, stage, pins, pins_hash, ctx, execution):
    """Form a gated proposal; neither success nor failure alters live artifacts."""
    verify(root, pins)
    before = ctx['report']; proposed = copy.deepcopy(before); additions = []; reused = []
    outcome = execution['status']; diagnostics = None
    remaining_failures = copy.deepcopy(before['computational_failures']); resolved_failures = []
    if outcome == 'exited' and execution.get('returncode') == 0:
        result = read_json(stable_read(secure(stage, 'worker_result.json')))
        require(result['status'] == 'success' and result['method'] == METHOD and result['pins_sha256'] == pins_hash,
                'Incompatible worker result')
        expected_files = {'filtered_candidate.json', *(e['file'] for e in result['environments'])}
        require(set(result['files']) == expected_files, 'Staged manifest file-set mismatch')
        actual_files = {str(p.relative_to(stage)) for p in (stage / 'environments').glob('*.json')}
        require(actual_files == expected_files - {'filtered_candidate.json'}, 'Unexpected staged environment file')
        for rel, expected in result['files'].items():
            require(sha(stable_read(secure(stage, rel))) == expected, 'Staged file hash mismatch')
        filtered = read_json(stable_read(secure(stage, 'filtered_candidate.json')))
        assert_filtered(ctx, filtered); diagnostics = filtered['series_audit']
        expected_components = [ids for ids in components(filtered) if len(ids) >= 2]
        require(len(result['environments']) == len(expected_components), 'Staged component count mismatch')
        for summary, ids in zip(result['environments'], expected_components):
            eid = pins['pool_id'] + '__' + sha(json.dumps([ctx['candidate']['failure']['source_series'],
                ctx['candidate']['failure']['core_smarts'], ids], separators=(',', ':')).encode())[:12]
            require(summary['environment_id'] == eid and summary['file'] == 'environments/' + eid + '.json', 'Wrong staged component ID/path')
            obj = read_json(stable_read(secure(stage, summary['file'])))
            require(obj['environment_id'] == eid and obj['nodes'] == subgraph(filtered, ids)['nodes']
                    and obj['edges'] == subgraph(filtered, ids)['edges'], 'Emitted chemistry differs from filtered component')
            require(obj['metadata']['source_metadata'] == ctx['pool']['metadata']
                    and obj['metadata']['source_pool_id'] == pins['pool_id'], 'Source/assay metadata changed')
            require(summary['nodes'] == len(ids) and summary['edges'] == len(obj['edges']), 'Staged summary count mismatch')
            live = secure(root, CAMPAIGN + '/' + summary['file'])
            if live.exists():
                require(stable_read(live) == stable_read(secure(stage, summary['file'])), 'Environment ID collision with different bytes: ' + eid)
                reused.append(eid)
            else:
                additions.append(summary)
        proposed['environments'].extend(copy.deepcopy(additions))
        represented = set()
        for summary in before['environments']:
            obj = read_json(stable_read(secure(root, CAMPAIGN + '/' + summary['file'])))
            if summary['source_series'] == ctx['candidate']['failure']['source_series']:
                represented.update(n['id'] for n in obj['nodes'])
        old_represented = set(represented)
        for summary in additions:
            represented.update(n['id'] for n in read_json(stable_read(secure(stage, summary['file'])))['nodes'])
        source = ctx['candidate']['failure']['source_series']
        matches = [row for row in proposed['normalization'] if row['source_series'] == source]
        require(len(matches) == 1 and matches[0]['represented_nodes'] == len(old_represented), 'Prior represented-node accounting mismatch')
        matches[0]['represented_nodes'] = len(represented)
        proposed['unrepresented_normalized_nodes'] = [e for e in proposed.get('unrepresented_normalized_nodes', [])
                                                     if e['node_id'] not in represented]
        proposed['series_attempts'].append({'source_series': source, 'component': ctx['candidate']['failure']['component'],
            'core_smarts': ctx['candidate']['failure']['core_smarts'], 'nodes': len(ctx['candidate']['node_ids']),
            'proposal': copy.deepcopy(ctx['candidate']['prior_attempt']['proposal']), 'matching_strategy': 'Greedy',
            'successful_timeout_budget': RDKIT_SECONDS, 'candidate_only_retry': evidence(pins, pins_hash),
            'node_exclusions': diagnostics['node_exclusions'], 'edge_rejection_counts': diagnostics['edge_rejection_counts']})
        selected_index = ctx['candidate']['failure_index']
        require(remaining_failures[selected_index] == ctx['candidate']['failure'], 'Selected failure changed during reconciliation')
        resolved_failures = [remaining_failures.pop(selected_index)]
        proposed['computational_failures'] = copy.deepcopy(remaining_failures) + [{'stage': 'candidate_only_review',
            'detail': 'Staged candidate succeeded; publication, source/report reconciliation, and independent audits are not approved/completed.'}]
        outcome = 'staged_success_pending_review'
    elif outcome == 'exited':
        outcome = 'worker_failed'
    require(outcome in ('staged_success_pending_review', 'worker_failed', 'wall_timeout'), 'Unexpected process outcome')
    proposed['status'] = 'needs_retry'
    proposed['candidate_only_retry'] = {**evidence(pins, pins_hash), 'staging_outcome': outcome,
        'resolved_prior_failures_if_approved': copy.deepcopy(resolved_failures),
        'remaining_prior_failures_if_approved': copy.deepcopy(remaining_failures),
        'prior_alignment_recovery_preserved_verbatim': True, 'existing_outputs_preserved': len(before['environments'])}
    require(proposed['environments'][:len(before['environments'])] == before['environments'], 'Existing summaries changed')
    require(proposed['alignment_recovery'] == before['alignment_recovery'], 'Prior strategy evidence changed')
    proposal = {'schema': 'selected-candidate-only-retry-proposal/v1', 'method': METHOD, 'publication_status': 'not_applied',
        'outcome': outcome, 'recommended_status_after_review': 'complete' if diagnostics is not None and not remaining_failures else 'needs_retry',
        'remaining_prior_failures_if_approved': copy.deepcopy(remaining_failures),
        'execution': execution, 'evidence': evidence(pins, pins_hash), 'new_environments': additions,
        'identical_existing_ids_not_added': reused, 'report': proposed, 'limitations': LIMITATIONS,
        'next_steps': ['Review additive recovery and reconcile original failed recovery history.',
                       'Independently audit new environments and all report-dependent evidence.',
                       'Publish only with a separate reviewed transaction; this utility has no publish command.']}
    verify(root, pins)
    write_new(stage, 'report_proposal.json', proposal)
    return proposal


def stage_retry(root, pins_path, pins_hash, stage_relative, *, runner=bounded_subprocess):
    pins = load_pins(root, pins_path, pins_hash); verify(root, pins); ctx = context(root, pins)
    stage = secure(root, stage_relative)
    require(stage.parent == secure(root, STAGING), 'Stage must be a new direct child of ' + STAGING)
    require(not stage.exists(), 'Refusing to reuse an existing staging directory')
    stage.mkdir(parents=True)
    with (stage / 'pins.json').open('xb') as out:
        raw_pins = stable_read(pins_path)
        require(sha(raw_pins) == pins_hash, 'Pins changed before stage capture')
        out.write(raw_pins)
    command = [sys.executable, '-B', str(secure(root, pins['producers']['script'])), '--worker',
               '--root', str(root), '--pins', str(pins_path), '--pins-sha256', pins_hash, '--stage', stage_relative]
    write_new(stage, 'request.json', {'method': METHOD, 'command': command, 'started_at_unix': time.time(),
        'pins_sha256': pins_hash, 'rdkit_timeout_seconds': RDKIT_SECONDS, 'wall_timeout_seconds': WALL_SECONDS,
        'operator_requirement': 'Single scheduled attempt after CPU slot is available; no competing writer for this pool.',
        'limitations': LIMITATIONS})
    try:
        execution = runner(command, stage)
        require(sha(stable_read(pins_path)) == pins_hash, 'Pins changed during worker')
        proposal = reconcile(root, stage, pins, pins_hash, ctx, execution)
        write_new(stage, 'completion.json', {'status': proposal['outcome'], 'finished_at_unix': time.time(),
            'pins_sha256': pins_hash, 'production_pins_unchanged': True,
            'proposal_sha256': sha(stable_read(stage / 'report_proposal.json')), 'publication_status': 'not_applied'})
        return proposal['outcome']
    except Exception as exc:
        write_new(stage, 'attention.json', {'status': 'needs_attention', 'error': repr(exc), 'publication_status': 'not_applied'})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--pins', type=Path, required=True)
    parser.add_argument('--pins-sha256', required=True)
    parser.add_argument('--stage')
    args = parser.parse_args(); root = args.root.resolve(); pins_path = args.pins.resolve()
    require(pins_path.is_relative_to(root), 'Pins must be in the workspace')
    secure(root, str(pins_path.relative_to(root)))
    pins = load_pins(root, pins_path, args.pins_sha256)
    require(secure(root, pins['producers']['script']) == Path(__file__).resolve(), 'Unexpected utility path')
    verify(root, pins); ctx = context(root, pins)
    if args.preflight:
        print(json.dumps({'status': 'preflight_pass', 'chemistry_attempts': 0, 'production_writes': 0,
            'pool_id': pins['pool_id'], 'existing_environments': len(ctx['report']['environments']),
            'candidate_nodes': len(ctx['local']['nodes']), 'candidate_edges': len(ctx['local']['edges']),
            'selected_component': ctx['candidate']['failure']['component'],
            'selected_failure_index': ctx['candidate']['failure_index'],
            'pinned_failure_count': len(pins['failure_set'])}))
        return 0
    require(args.stage is not None, '--stage is required')
    if args.worker:
        # Default OS signal disposition can interrupt native C++ even if the
        # controller itself disappears. No Python handler can reliably do so.
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(WALL_SECONDS)
        stage = secure(root, args.stage)
        require(stage.parent == secure(root, STAGING) and stage.is_dir(), 'Invalid worker stage')
        request = read_json(stable_read(stage / 'request.json'))
        require(request['pins_sha256'] == args.pins_sha256 and request['method'] == METHOD, 'Worker request mismatch')
        write_new(stage, 'worker_started.json', {'pid': os.getpid(), 'started_at_unix': time.time(),
                                               'attempt': 1, 'pins_sha256': args.pins_sha256})
        try:
            chemical_worker(root, stage, pins, args.pins_sha256)
        except Exception as exc:
            write_new(stage, 'worker_failure.json', {'status': 'failed', 'error': repr(exc), 'method': METHOD})
            raise
        return 0
    status = stage_retry(root, pins_path, args.pins_sha256, args.stage)
    print(json.dumps({'status': status, 'publication_status': 'not_applied', 'stage': args.stage}))
    return 0 if status == 'staged_success_pending_review' else 2


if __name__ == '__main__':
    sys.exit(main())
