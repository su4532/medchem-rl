"""Recover saved R-group timeouts with an explicitly recorded Greedy alignment.

The frozen series module is compiled with exactly one matching-enum replacement.
Only previously failed core/source-series pairs use that variant. Prior global
core proposals are replayed on identical node sets, without rerunning timed MCS.
All reconstruction and edge predicates remain unchanged. This is a deterministic
alignment convention, not an exhaustive alignment or graph-completeness claim.
Run only after the original worker has stopped and saved a needs_retry report.
"""
import argparse
import copy
import gzip
import hashlib
import json
import sys
import time
import types
from pathlib import Path

import rdkit
import build_environments as builder


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def greedy_module():
    path = builder.ROOT.parent / 'pilot/medchem_env/series.py'
    source = path.read_text()
    old = 'params.matchingStrategy = rdRGroupDecomposition.RGroupMatching.GreedyChunks'
    new = 'params.matchingStrategy = rdRGroupDecomposition.RGroupMatching.Greedy'
    if source.count(old) != 1:
        raise ValueError('Frozen matching-strategy statement no longer has one exact occurrence')
    derived = source.replace(old, new)
    module = types.ModuleType('medchem_env.series_greedy_recovery')
    module.__package__ = 'medchem_env'
    exec(compile(derived, str(path) + ' [Greedy recovery]', 'exec'), module.__dict__)
    return module, {'frozen_series_file': str(path), 'frozen_series_sha256': sha(source.encode()),
                    'derived_series_sha256': sha(derived.encode()), 'single_replacement': [old, new]}


def _recover(pid, state):
    root = builder.ROOT
    report_path = root / 'reports/pool_builds' / (pid + '.json')
    previous_raw = report_path.read_bytes()
    previous = json.loads(previous_raw)
    if previous.get('status') != 'needs_retry' or previous.get('builder_version') != builder.VERSION:
        raise ValueError('Recovery requires a current-version needs_retry report: ' + pid)
    source_path = root / previous['input_file']
    if sha(source_path.read_bytes()) != previous['input_sha256']:
        raise ValueError('Source input changed; run the ordinary builder before alignment recovery')
    failures = previous.get('computational_failures', [])
    if not failures or any(f['stage'] != 'fixed_core_decomposition' for f in failures):
        raise ValueError('This recovery only handles fixed-core decomposition failures')
    failed = {(f['source_series'], f['component'], f['core_smarts']) for f in failures}
    backup = root / 'reports/retry_history' / (pid + '__' + sha(previous_raw)[:16] + '.json')
    backup.parent.mkdir(parents=True, exist_ok=True)
    if not backup.exists():
        backup.write_bytes(previous_raw)

    # Preserve every original global proposal on its exact normalized component.
    proposals = {}
    raw_graph_hashes = {}
    raw_graph_canonical_hashes = {}
    failed_signatures = {}
    source_series = {a['source_series'] for a in previous['series_attempts']}
    for name in source_series:
        graph_path = root / 'graphs' / (pid + '__' + sha(name.encode())[:8] + '.json.gz')
        raw = graph_path.read_bytes()
        rel = str(graph_path.relative_to(root))
        graph_backup = root / 'reports/retry_history' / (pid + '__graph__' + sha(raw) + '.json.gz')
        if not graph_backup.exists():
            graph_backup.write_bytes(raw)
        raw_graph_hashes[rel] = {'sha256': sha(raw), 'archived_file': str(graph_backup.relative_to(root))}
        graph = json.loads(gzip.decompress(raw))
        raw_graph_canonical_hashes[rel] = sha(json.dumps(graph, sort_keys=True, separators=(',', ':')).encode())
        components = builder.connected(graph)
        for index, component in enumerate(components):
            if len(component) < 2:
                continue
            attempts = [a for a in previous['series_attempts'] if a['source_series'] == name and a['component'] == index]
            global_attempts = [a for a in attempts if not a['proposal'].get('fallback')]
            ids = tuple(component)
            if len(global_attempts) > 1:
                raise ValueError('Multiple original global proposals for one component')
            if global_attempts:
                attempt = global_attempts[0]
                value = (attempt['core_smarts'], attempt['proposal'])
                if len(ids) != attempt['nodes']:
                    raise ValueError('Prior global proposal does not cover its original component')
            elif attempts:
                proposal = {k: v for k, v in attempts[0]['proposal'].items() if k != 'fallback'}
                value = (None, proposal)
            else:
                exclusions = [e for e in previous.get('exclusions', []) if e.get('source_series') == name
                              and e.get('component') == index and 'proposal' in e]
                if len(exclusions) != 1:
                    raise ValueError('Cannot replay original absent core proposal')
                value = (None, exclusions[0]['proposal'])
            if ids in proposals and proposals[ids] != value:
                raise ValueError('Conflicting prior global proposals on an identical node set')
            proposals[ids] = value
            local_failures = [f for f in failures if f['source_series'] == name and f['component'] == index]
            fallback_nodes = None
            for failure in local_failures:
                core = failure['core_smarts']
                matching = [a for a in attempts if a['core_smarts'] == core]
                if len(matching) != 1:
                    raise ValueError('Cannot identify original failed candidate')
                if matching[0]['proposal'].get('fallback'):
                    if fallback_nodes is None:
                        fallback_nodes = dict(builder.fallback_cores(builder.subgraph(graph, component)))
                    candidate_ids = tuple(fallback_nodes[core])
                else:
                    candidate_ids = ids
                if len(candidate_ids) != matching[0]['nodes']:
                    raise ValueError('Original failed candidate node-set size changed')
                signature = (name, core, candidate_ids)
                failed_signatures[signature] = (name, index, core)
    if set(failed_signatures.values()) != failed:
        raise ValueError('Failed-core candidate reconstruction is incomplete')

    module, implementation = greedy_module()
    producer_files = {}
    source_archive = root / 'reports/retry_history/producer_sources'
    source_archive.mkdir(parents=True, exist_ok=True)
    for path in [Path(__file__), Path(builder.__file__), root / 'src/fragment_cache.py', root / 'src/ingest_curated.py',
                 root.parent / 'pilot/medchem_env/graph.py', root.parent / 'pilot/medchem_env/series.py',
                 root.parent / 'pilot/medchem_env/runtime.py']:
        raw = path.read_bytes()
        archived = source_archive / (path.stem + '__' + sha(raw) + '.py')
        if not archived.exists():
            archived.write_bytes(raw)
        producer_files[str(path)] = {'sha256': sha(raw), 'archived_file': str(archived.relative_to(root))}
    evidence = {'method': 'Greedy only for previously failed fixed cores',
                'original_report': str(backup.relative_to(root)), 'original_report_sha256': sha(previous_raw),
                'input_sha256': previous['input_sha256'], 'prior_raw_graph_sha256': raw_graph_hashes,
                'prior_raw_graph_canonical_sha256': raw_graph_canonical_hashes,
                'failed_candidates': [{'source_series': k[0], 'core_smarts': k[1], 'node_count': len(k[2]),
                                       'sorted_node_ids_sha256': sha(json.dumps(k[2]).encode()), 'component': v[1]}
                                      for k, v in sorted(failed_signatures.items())],
                'preserved_core_decisions': len(proposals), 'rdkit_version': rdkit.__version__,
                'producer_files': producer_files,
                'recovery_script_sha256': sha(Path(__file__).read_bytes()), **implementation,
                'limitation': 'Symmetry alignment can change edge coverage. Chemical validity is separately audited; alignment is not exhaustive.'}
    ordinary_filter, ordinary_propose, ordinary_save = builder.filter_series, builder.propose_core, builder.save
    attempted_failed = set()

    def save_while_verifying(path, payload):
        if Path(path) == report_path:
            pending = copy.deepcopy(payload)
            pending['status'] = 'needs_retry'
            pending['alignment_recovery'] = {**evidence, 'verification_status': 'in_progress'}
            pending.setdefault('computational_failures', []).append(
                {'stage': 'alignment_recovery', 'detail': 'Recovery postchecks have not completed'})
            ordinary_save(path, pending)
        else:
            ordinary_save(path, payload)

    def choose_core(nodes):
        key = tuple(sorted(n['id'] for n in nodes))
        if key not in proposals:
            raise ValueError('Normalized component drift: refusing to rerun timed core discovery during recovery')
        return copy.deepcopy(proposals[key])

    def choose_alignment(graph, core, **kwargs):
        name = kwargs.get('series_name', '')
        prefix = pid + ':'
        if not name.startswith(prefix):
            raise ValueError('Unexpected pool context in recovery')
        source = name[len(prefix):]
        signature = (source, core, tuple(sorted(kwargs['node_ids'])))
        use_greedy = signature in failed_signatures
        if use_greedy:
            attempted_failed.add(failed_signatures[signature])
        fn = module.filter_series if use_greedy else ordinary_filter
        result = fn(graph, core, **kwargs)
        result['series_audit']['matching_strategy'] = 'Greedy' if use_greedy else 'GreedyChunks'
        if use_greedy:
            result['series_audit']['alignment_recovery'] = evidence
        return result

    save_while_verifying(report_path, previous)
    state['started'] = True
    try:
        builder.propose_core, builder.filter_series, builder.save = choose_core, choose_alignment, save_while_verifying
        result = builder.process(str(source_path))
    finally:
        builder.propose_core, builder.filter_series, builder.save = ordinary_propose, ordinary_filter, ordinary_save
    missing = failed - attempted_failed
    if missing:
        result['computational_failures'].append({'stage': 'alignment_recovery', 'detail': 'Previously failed cores were not attempted',
                                                 'core_source_pairs': sorted([list(x) for x in missing])})
        result['status'] = 'needs_retry'
    if sha(source_path.read_bytes()) != previous['input_sha256']:
        result['computational_failures'].append({'stage': 'alignment_recovery', 'detail': 'Source input changed during recovery'})
        result['status'] = 'needs_retry'
    for filename, original in producer_files.items():
        if sha(Path(filename).read_bytes()) != original['sha256']:
            result['computational_failures'].append({'stage': 'alignment_recovery', 'detail': 'Producer source changed during recovery', 'file': filename})
            result['status'] = 'needs_retry'
    for rel, expected in raw_graph_canonical_hashes.items():
        graph = json.loads(gzip.decompress((root / rel).read_bytes()))
        actual = sha(json.dumps(graph, sort_keys=True, separators=(',', ':')).encode())
        if actual != expected:
            result['computational_failures'].append({'stage': 'alignment_recovery', 'detail': 'Normalized raw graph changed',
                                                     'graph': rel, 'before_sha256': expected, 'after_sha256': actual})
            result['status'] = 'needs_retry'
    for attempt in result['series_attempts']:
        key = (attempt['source_series'], attempt['component'], attempt['core_smarts'])
        attempt['matching_strategy'] = 'Greedy' if key in failed else 'GreedyChunks'
    result['alignment_recovery'] = {**evidence, 'verification_status': 'passed' if result['status'] == 'complete' else 'failed'}
    builder.save(report_path, result)
    return {'pool_id': pid, 'status': result['status'], 'environments': len(result['environments']),
            'seconds': result['seconds'], 'report_sha256': sha(report_path.read_bytes()), 'evidence': evidence}


def recover(pid):
    state = {}
    try:
        return _recover(pid, state)
    except Exception as exc:
        if not state.get('started'):
            raise
        path = builder.ROOT / 'reports/pool_builds' / (pid + '.json')
        report = json.loads(path.read_text())
        report['status'] = 'needs_retry'
        report.setdefault('computational_failures', []).append(
            {'stage': 'alignment_recovery', 'detail': repr(exc)})
        report.setdefault('alignment_recovery', {})['verification_status'] = 'failed'
        builder.save(path, report)
        return {'pool_id': pid, 'status': 'needs_retry', 'error': repr(exc),
                'environments': len(report.get('environments', [])), 'report_sha256': sha(path.read_bytes())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', action='append', required=True)
    args = parser.parse_args()
    results = []
    for pid in args.pool:
        result = recover(pid)
        results.append(result)
        print(json.dumps({k: v for k, v in result.items() if k != 'evidence'}), flush=True)
        builder.save(builder.ROOT / 'reports/alignment_recovery_last_run.json',
                     {'updated_at_unix': time.time(), 'results': results})
    return int(any(r['status'] != 'complete' for r in results))


if __name__ == '__main__':
    sys.exit(main())
