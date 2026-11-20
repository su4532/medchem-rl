"""Reviewed candidate-only additive publication; no chemistry, audit or admission.

Reconciliation is read-only. Publication requires a hash-pinned concrete review,
an explicitly complete prior-process inventory, and the existing broad/recovery
flocks. New environment staging audits remain separate; canonical audits are
pending after the report-last commit. Interrupted journals require manual review.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import copy
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import time

C = 'bindingdb_campaigns/'
SELF = C + 'src/publish_candidate_additions.py'
BASE = C + 'staging/candidate_publication/'
VERSION = 'bindingdb-environments-v5'
PROTOCOL = C + 'reports/progress/staged_candidate_audit_publication_protocol.json'
REVIEW = C + 'audits/patent/staged-publication-protocol-independent-review-v2.json'
GUARD = C + 'audits/chemistry/static_parallel_audits.py'
SINGLE = C + 'src/stage_candidate_retry.py'
SELECTED = C + 'src/stage_selected_candidate_retry.py'
VALIDATOR = C + 'src/validate_environments.py'
RUNTIME = 'pilot/medchem_env/runtime.py'
CODE = {
    SINGLE: '49b6f964433c7cd7db4c365818ba8f9615e4cbab3453be3c2f77d883232bfad0',
    SELECTED: '387af8c25e62fb084d367186a6b7b8f503b933a7942b577756552d386fb02c02',
    GUARD: 'df2f363297743b8520445b4da4d0be155a17b21824206f56f59597d2de6a1a1b',
    VALIDATOR: '1c26d2315733c7aa8c102d54d60d63718b2b79c38d1311fae3861cc7d282e0b1',
    RUNTIME: '914e2c5ad4f98e6539b6f796088b9d415c50066f2a3a1150d713dc2e6ed36fb4',
    PROTOCOL: '1d3a2f9f8bfe894734e5b97fe56f5657f5e63ed8e859cf7da9ee7b0219a6fb30',
    REVIEW: 'd50fe54c218f38587e804bceb159f6e3489d75469dd0847b14c645e469ccb702',
}
ALLOWED = {
    '97b733b5813759dea96a06255e296e2c0f7fa9f881cbe445554e6c1436bdbda5': ('bindingdb_patents_94d927d49e8c5e83', SINGLE),
    '1785282d0c4275a81104810f6d89a96e64dedf3da06e7fb7834a7c1da05d9218': ('bindingdb_patents_84b2f227099f570b', SINGLE),
    '7e75036f24d4ae6b1359930dc36db74f354261ac072425c516d80a008448ed4a': ('bindingdb_patents_7d94da45139426b1', SELECTED),
    '537edab38f9bf69e56eaced4894eb8a9797e107fdaff7f1e70ad1b1dbfd5d914': ('bindingdb_patents_7d94da45139426b1', SELECTED),
}
LIMITS = ['Additive construction transaction only; canonical admission, catalog and goal completion remain pending.',
          'Original failures/strategies and successful outputs are preserved; no exhaustive alignment or source-gold claim.',
          'Partial publication invalidates all old sibling manifests; a later retry needs a fresh reviewed baseline.',
          'Sampled hashes/process checks do not prove absence of transient change-and-revert.']


class PublicationError(ValueError):
    pass


def require(ok, message):
    if not ok: raise PublicationError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def signature(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def safe(root, name):
    require(isinstance(name, str) and name and not PurePosixPath(name).is_absolute()
            and '..' not in PurePosixPath(name).parts and str(PurePosixPath(name)) == name, 'Unsafe relative path')
    p = root / name
    for q in (p, *p.parents):
        if q == root: break
        require(not q.is_symlink(), 'Symlink path forbidden')
    require(p.resolve().is_relative_to(root), 'Path escape')
    return p


def raw(path):
    a = path.stat(); data = path.read_bytes(); b = path.stat()
    require(all(getattr(a, k) == getattr(b, k) for k in ('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns'))
            and len(data) == b.st_size, 'Read-raced file')
    return data


def parse(data):
    def pairs(items):
        out = {}
        for k, v in items:
            require(k not in out, 'Duplicate JSON key'); out[k] = v
        return out
    return json.loads(data, object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(PublicationError('Nonfinite JSON')))


def read(root, name, expected=None):
    data = raw(safe(root, name)); digest = sha(data)
    require(expected is None or digest == expected, 'Pin drift: ' + name)
    return parse(data), digest


def verify(root, pins):
    for name, digest in pins.items():
        require(isinstance(digest, str) and len(digest) == 64 and sha(raw(safe(root, name))) == digest, 'Pin drift: ' + name)


def union_pins(target, other):
    for name, digest in other.items():
        require(name not in target or target[name] == digest, 'Conflicting pin: ' + name); target[name] = digest


def load_module(root, name):
    verify(root, {name: CODE[name]})
    spec = importlib.util.spec_from_file_location('reviewed_' + Path(name).stem, safe(root, name))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def pool_inventory(root, pid):
    return {kind: sorted(str(p.relative_to(root)) for p in safe(root, directory).glob(pid + suffix))
            for kind, directory, suffix in [('environments', C+'environments', '__*.json'),
                ('audits', C+'audits/chemistry/full', '__*.validation.json')]}


def audit_check(root, row, env_file, env, pins):
    require(row['environment_file'] == env_file, 'Audit input ownership/path mismatch')
    audit, ah = read(root, row['file'], row['sha256']); union_pins(pins, {row['file']: ah})
    require(audit.get('environment') == str(safe(root, env_file).resolve())
            and audit.get('environment_id') == env['environment_id']
            and audit.get('sha256') == pins[env_file] and audit.get('validator_sha256') == CODE[VALIDATOR], 'Audit identity/hash mismatch')
    require(audit.get('passed') is True and all(audit.get(k, {}).get('passed') is True and audit[k].get('errors') == []
            for k in ('chemistry','measurements','runtime')), 'Canonical staged/retained audit failed; no generic composite waiver')
    n, e = len(env['nodes']), len(env['edges'])
    expected = {'chemistry': {'nodes_checked': n, 'R_group_assemblies_checked': n, 'edges_checked': e, 'connected_components': 1},
                'measurements': {'nodes_checked': n, 'raw_records_checked': sum(len(v['measurement']['source_records']) for v in env['nodes'])},
                'runtime': {'successful_steps': n-1, 'observations_checked': n, 'public_edge_directions_checked': e,
                            'declared_starts_reach_all_nodes': len(env['starts']), 'private_label_invariance_checks': 1, 'budget_scenarios_checked': 3}}
    require(all(audit[section].get('counts', {}).get(k, 0) == v for section, cs in expected.items() for k, v in cs.items()), 'Incomplete audit coverage')


def stage_check(root, row, pins):
    directory = row['directory']; stage = safe(root, directory)
    captured = directory + '/pins.json'; p, ph = read(root, captured, row['pins_sha256'])
    require(ph in ALLOWED and ALLOWED[ph] == (p['pool_id'], p['producers']['script']), 'Unreviewed candidate manifest')
    helper = load_module(root, p['producers']['script'])
    require(stage.parent == safe(root, helper.STAGING), 'Wrong stage directory')
    helper.load_pins(root, safe(root, captured), ph); helper.verify(root, p); ctx = helper.context(root, p)
    expected_files = {str(q.relative_to(stage)) for q in stage.rglob('*') if q.is_file()}
    require(not {'attention.json','worker_failure.json'} & expected_files, 'Failed/attention stage cannot resolve a failure')
    mandatory = {'pins.json','request.json','worker.log','completion.json','worker_result.json','filtered_candidate.json','report_proposal.json'}
    require(mandatory <= expected_files, 'Incomplete successful stage')
    for name in expected_files:
        full = directory + '/' + name; union_pins(pins, {full: sha(raw(safe(root, full)))})
    completion, _ = read(root, directory+'/completion.json', row['completion_sha256'])
    proposal, proposal_hash = read(root, directory+'/report_proposal.json', row['proposal_sha256'])
    require(completion.get('status') == 'staged_success_pending_review' and completion.get('production_pins_unchanged') is True
            and completion.get('publication_status') == 'not_applied' and completion.get('pins_sha256') == ph
            and completion.get('proposal_sha256') == proposal_hash, 'Unsuccessful/inconsistent stage completion')
    require(proposal.get('execution', {}).get('status') == 'exited' and proposal['execution'].get('returncode') == 0, 'Unsuccessful execution')
    # Reuse the exact reviewed reconciler with an in-memory sink: no stage write.
    writes = {}
    helper.write_new = lambda ignored_stage, name, value: writes.setdefault(name, copy.deepcopy(value))
    reconstructed = helper.reconcile(root, stage, p, ph, ctx, proposal['execution'])
    require(reconstructed == proposal and set(writes) == {'report_proposal.json'}, 'Staged proposal differs from frozen reconciliation')
    union_pins(pins, {name: value['sha256'] for name, value in p['files'].items()})
    return p, ctx, proposal


def coverage(root, baseline, report, graph, pool, envs):
    rows = {r['id']: r for r in pool['records']}; nodes = {n['id']: n for n in graph['nodes']}
    edges = {(e['source'],e['target']):e for e in graph['edges']}
    require(len(rows) == len(pool['records']) and len(nodes) == len(graph['nodes']), 'Duplicate source/raw node identity')
    require(len(edges) == len(graph['edges']), 'Duplicate raw edge identity')
    require(baseline['source_rows'] == len(rows), 'Source row count mismatch')
    represented, attached = set(), set()
    for summary, env in envs:
        require(env['environment_id'] == summary['environment_id'] and env['metadata']['source_pool_id'] == pool['pool_id']
                and env['metadata']['source_metadata'] == pool['metadata'] and env['metadata']['builder_version'] == VERSION,
                'Environment source/assay identity mismatch')
        require(len(env['nodes']) == summary['nodes'] and len(env['edges']) == summary['edges'], 'Summary count mismatch')
        require(len({n['id'] for n in env['nodes']})==len(env['nodes'])
                and len({(e['source'],e['target']) for e in env['edges']})==len(env['edges']), 'Duplicate emitted identity')
        for edge in env['edges']:
            key=(edge['source'],edge['target']); require(key in edges,'Emitted edge not in saved raw graph')
            clean=copy.deepcopy(edge);clean.pop('series_edit',None);old=edges[key]
            if 'witnesses' in old['edit']:
                require(all(w in old['edit']['witnesses'] for w in clean['edit'].get('witnesses',[])), 'New raw-edge witness')
                clean['edit']['witnesses']=old['edit']['witnesses']
            require(clean==old,'Emitted raw edge changed')
        for node in env['nodes']:
            require(nodes.get(node['id']) == node, 'Environment node/measurement differs from saved raw graph')
            embedded = node['measurement']['source_records']; ids = [r['id'] for r in embedded]
            require(len(set(ids)) == len(ids) and sorted(ids) == sorted(node['source_ids'])
                    and all(rows.get(r['id']) == r for r in embedded), 'Embedded source row mismatch')
            represented.add(node['id']); attached.update(ids)
    prior_ids = {r['node_id'] for r in baseline['unrepresented_normalized_nodes']}
    require(len(prior_ids)==len(baseline['unrepresented_normalized_nodes']) and
            all(sorted(r.get('source_ids',[]))==sorted(nodes[r['node_id']]['source_ids']) for r in baseline['unrepresented_normalized_nodes']),
            'Unrepresented source disposition mismatch')
    prior_represented = {n['id'] for summary, env in envs[:len(baseline['environments'])] for n in env['nodes']}
    require(prior_ids == set(nodes)-prior_represented, 'Baseline unrepresented-node coverage mismatch')
    require(len(baseline['normalization']) == 1 and baseline['normalization'][0]['represented_nodes'] == len(prior_represented)
            and baseline['normalization'][0]['valid_measured_nodes'] == len(nodes)
            and baseline['normalization'][0]['local_edges'] == len(graph['edges']), 'Baseline normalization mismatch')
    report['normalization'][0]['represented_nodes'] = len(represented)
    report['unrepresented_normalized_nodes'] = [r for r in baseline['unrepresented_normalized_nodes'] if r['node_id'] not in represented]
    dispositioned = set()
    for kind in ('exclusions','structure_exclusions','unrepresented_normalized_nodes'):
        for item in report.get(kind, []):
            dispositioned.update(item.get('source_ids', []))
            if item.get('source_id'): dispositioned.add(item['source_id'])
    require(set(nodes)-represented == {r['node_id'] for r in report['unrepresented_normalized_nodes']}, 'Unrepresented-node mismatch')
    require(attached | dispositioned == set(rows) and not (attached | dispositioned)-set(rows), 'Unaccounted/unknown source records')
    return {'source_rows': len(rows), 'represented_normalized_nodes': len(represented),
            'represented_source_ids': len(attached), 'dispositioned_source_ids': len(dispositioned),
            'unrepresented_normalized_nodes': len(nodes)-len(represented), 'unknown_or_unaccounted_ids': []}


def reconcile(root, acceptance_file, acceptance_hash):
    """Pure read-only reconciliation; no validator/chemistry execution or publication."""
    verify(root, CODE)
    acceptance, ah = read(root, acceptance_file, acceptance_hash)
    require(acceptance.get('schema') == 'candidate-stage-acceptance/v1'
            and acceptance.get('status') == 'approved_for_reconciliation', 'Unapproved stage acceptance')
    require(acceptance.get('review_evidence'), 'Missing independent acceptance evidence')
    pins = {**CODE, SELF: sha(raw(safe(root, SELF))), acceptance_file: ah}
    for e in acceptance['review_evidence']: union_pins(pins, {e['file']: e['sha256']})
    verify(root, pins)
    stage_rows = acceptance['stages']; require(1 <= len(stage_rows) <= 2, 'Only one pool and up to two selected candidates supported')
    checked = [stage_check(root, row, pins) for row in stage_rows]
    p0, ctx, _ = checked[0]; baseline = ctx['report']; pid = p0['pool_id']
    source = p0['candidate']['failure']['source_series']; resolved = {}
    before_outputs = {s['environment_id']: s for s in baseline['environments']}; additions = {}; attempts = []
    require(len(before_outputs) == len(baseline['environments']), 'Duplicate retained ID')
    for index, (p, subctx, proposal) in enumerate(checked):
        require(p['pool_id'] == pid and p['report_file'] == p0['report_file'] and p['files'][p['report_file']] == p0['files'][p0['report_file']]
                and subctx['report'] == baseline and subctx['pool'] == ctx['pool'] and subctx['graph'] == ctx['graph']
                and p['existing_environment_files'] == p0['existing_environment_files'], 'Proposals do not share the same pinned baseline')
        f = p['candidate']['failure']; key = signature(f)
        require(key not in resolved and f in baseline['computational_failures'] and f['source_series'] == source, 'Duplicate/unknown resolved failure')
        resolved[key] = {'failure': copy.deepcopy(f), 'stage': stage_rows[index]['directory'], 'pins_sha256': stage_rows[index]['pins_sha256']}
        attempts.append(proposal['report']['series_attempts'][-1])
        for summary in proposal['new_environments']:
            eid = summary['environment_id']; name = stage_rows[index]['directory'] + '/' + summary['file']
            require(eid not in before_outputs, 'Retained environment collision')
            item = {'summary': summary, 'source_file': name, 'sha256': pins[name], 'destination': C+summary['file']}
            require(eid not in additions or (additions[eid]['summary'] == summary and additions[eid]['sha256'] == item['sha256']), 'Conflicting staged ID collision')
            if eid not in additions or name < additions[eid]['source_file']: additions[eid] = item
    require(sorted(resolved) == acceptance['resolved_failure_sha256'], 'Accepted candidate signature set mismatch')
    report = copy.deepcopy(baseline)
    ordered = [additions[eid] for eid in sorted(additions)]
    report['environments'].extend(copy.deepcopy([a['summary'] for a in ordered]))
    report['series_attempts'].extend(sorted(copy.deepcopy(attempts), key=lambda x: (x['source_series'],x['component'],x['core_smarts'])))
    report['computational_failures'] = [copy.deepcopy(f) for f in baseline['computational_failures'] if signature(f) not in resolved]
    report['status'] = 'needs_retry' if report['computational_failures'] else 'complete'
    report['candidate_publication'] = {'schema':'candidate-additive-reconciliation/v1', 'original_report_sha256': p0['files'][p0['report_file']]['sha256'],
        'acceptance_file': acceptance_file, 'acceptance_sha256': ah, 'resolved': [resolved[k] for k in sorted(resolved)],
        'original_failure_set': copy.deepcopy(baseline['computational_failures']), 'remaining_failure_set': copy.deepcopy(report['computational_failures']),
        'canonical_admission': 'pending_postcommit_canonical_audits', 'limitations': LIMITS}
    envs, audit_copies = [], []
    current_inventory = pool_inventory(root, pid)
    require(current_inventory['environments'] == sorted(p0['existing_environment_files']), 'Retained physical inventory drift')
    env_files = {s['environment_id']: C+s['file'] for s in baseline['environments']}
    env_files.update({a['summary']['environment_id']:a['source_file'] for a in ordered})
    require(set(acceptance['audits']) == set(env_files), 'Independent audit set does not cover exact final inventory')
    for s in report['environments']:
        eid = s['environment_id']; name = env_files[eid]; env, _ = read(root, name, pins[name]); envs.append((s, env))
        audit_check(root, acceptance['audits'][eid], name, env, pins)
        canonical = C+'audits/chemistry/full/'+eid+'.validation.json'
        if safe(root, canonical).exists():
            require(eid in before_outputs, 'New environment has pre-existing canonical audit collision')
            require(raw(safe(root, canonical)) == raw(safe(root, acceptance['audits'][eid]['file'])), 'Retained canonical baseline differs; no overwrite permitted')
        elif eid in before_outputs:
            audit_copies.append({'source_file':acceptance['audits'][eid]['file'],'destination':canonical,'sha256':acceptance['audits'][eid]['sha256']})
    require(set(current_inventory['audits']) <= {C+'audits/chemistry/full/'+eid+'.validation.json' for eid in before_outputs}, 'Orphan canonical audit collision')
    union_pins(pins, {name:sha(raw(safe(root,name))) for name in current_inventory['audits']})
    summary = coverage(root, baseline, report, ctx['graph'], ctx['pool'], envs)
    for addition in ordered: require(not safe(root, addition['destination']).exists(), 'Destination collision')
    verify(root, pins)
    require(pool_inventory(root,pid) == current_inventory, 'Inventory changed during reconciliation')
    return {'schema':'candidate-publication-transaction/v1','pool_id':pid,'files':pins,'acceptance_file':acceptance_file,
            'acceptance_sha256':ah,'report_file':p0['report_file'],'report_before_sha256':p0['files'][p0['report_file']]['sha256'],
            'report_after':report,'report_after_sha256':sha(encoded(report)),'inventory_before':current_inventory,
            'new_environments':ordered,'retained_audit_copies':sorted(audit_copies,key=lambda a:a['destination']),
            'coverage':summary,'canonical_admission':'pending_postcommit_canonical_audits','limitations':LIMITS}


def fsync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


def write_absent(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
    fsync_directory(path.parent)


def final_inventory(transaction):
    return {'environments':sorted(transaction['inventory_before']['environments']+[a['destination'] for a in transaction['new_environments']]),
            'audits':sorted(transaction['inventory_before']['audits']+[a['destination'] for a in transaction['retained_audit_copies']])}


def handoff_check(root, approval, snapshot):
    prior = approval.get('prior_processes', []); inventory = approval.get('process_inventory', {})
    require(prior and all(type(p.get('pid')) is int and p['pid']>0 and p.get('started') and p.get('command') for p in prior), 'Missing prior process identities')
    ids = {p['pid'] for p in prior}; children = [p for p in prior if p.get('role') in ('producer_child','audit_child')]
    require(len(ids)==len(prior) and {'main','recovery','scoped','broad_coordinator'} <= {p.get('role') for p in prior}, 'Incomplete parent inventory')
    require(inventory.get('all_known_children_included') is True and isinstance(inventory.get('known_child_pids'),list)
            and len(set(inventory['known_child_pids'])) == len(inventory['known_child_pids'])
            and set(inventory['known_child_pids']) == {p['pid'] for p in children}
            and all(p.get('parent_pid') in ids for p in children), 'Incomplete known-child inventory')
    guard = load_module(root, GUARD); guard.quiescent(approval, {}, snapshot or guard.processes)


@contextmanager
def locks(root):
    with ExitStack() as stack:
        for name in (C+'audits/chemistry/broad-audit-queue.lock', C+'reports/alignment_recovery_queue.lock'):
            path = safe(root, name); require(path.is_file(), 'Existing coordinator lock missing')
            f = stack.enter_context(path.open('r+'))
            try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc: raise PublicationError('Coordinator still owns lock') from exc
        yield


def publish(root, transaction_file, transaction_hash, approval_file, approval_hash, *, snapshot=None, checkpoint=lambda _:None):
    """One report-last transaction; interrupted journals fail closed, never auto-retry."""
    verify(root, CODE)
    transaction, th = read(root, transaction_file, transaction_hash); approval, ah = read(root, approval_file, approval_hash)
    require(transaction.get('schema') == 'candidate-publication-transaction/v1', 'Unknown transaction')
    require(approval.get('schema') == 'candidate-publication-approval/v1' and approval.get('status') == 'approved_for_exact_transaction'
            and approval.get('transaction_sha256') == th and approval.get('publisher_sha256') == sha(raw(safe(root,SELF)))
            and approval.get('review_evidence'), 'Missing concrete transaction approval')
    approval_pins = {approval_file:ah, transaction_file:th, **{e['file']:e['sha256'] for e in approval['review_evidence']}}
    verify(root,approval_pins)
    with locks(root):
        handoff_check(root,approval,snapshot)
        run = safe(root,BASE+'runs/'+th); final = run/'committed.json'
        if run.exists():
            require(not (run/'needs_attention.json').exists(), 'Interrupted journal needs attention; manual ownership/recovery review required')
            require(final.is_file(), 'Interrupted journal; manual ownership/recovery review required')
            receipt = parse(raw(final)); require(receipt['transaction_sha256']==th and receipt['approval_sha256']==ah
                and receipt.get('status')=='published_canonical_audits_pending' and receipt.get('canonical_admission') is False
                and receipt.get('goal_complete') is False and receipt.get('report_sha256')==transaction['report_after_sha256']
                and receipt.get('inventory_after')==final_inventory(transaction), 'Committed receipt mismatch')
            require(sha(raw(run/'transaction.json'))==th and sha(raw(run/'approval.json'))==ah
                and sha(raw(run/'report_before.json'))==transaction['report_before_sha256']
                and sha(raw(run/'report_after.json'))==transaction['report_after_sha256'], 'Archived transaction evidence drift')
            for name in transaction['inventory_before']['environments']+transaction['inventory_before']['audits']:
                require(sha(raw(run/'before-images'/name))==transaction['files'][name], 'Retained before-image drift')
            unchanged = {n:h for n,h in transaction['files'].items() if n!=transaction['report_file']}
            verify(root,unchanged); verify(root,{transaction['report_file']:transaction['report_after_sha256']})
            for a in transaction['new_environments']+transaction['retained_audit_copies']: verify(root,{a['destination']:a['sha256']})
            require(pool_inventory(root,transaction['pool_id']) == receipt['inventory_after'], 'Committed inventory drift')
            return dict(receipt, idempotent_noop=True)
        # Do not trust serialized classification/coverage: reproduce it before any write.
        expected = reconcile(root,transaction['acceptance_file'],transaction['acceptance_sha256'])
        require(expected == transaction, 'Transaction differs from current frozen reconciliation')
        handoff_check(root,approval,snapshot); verify(root,approval_pins)
        run.mkdir(parents=True); fsync_directory(run.parent)
        write_absent(run/'transaction.json',raw(safe(root,transaction_file)))
        write_absent(run/'approval.json',raw(safe(root,approval_file)))
        write_absent(run/'report_before.json',raw(safe(root,transaction['report_file'])))
        write_absent(run/'report_after.json',encoded(transaction['report_after']))
        for name in transaction['inventory_before']['environments']+transaction['inventory_before']['audits']:
            write_absent(run/'before-images'/name,raw(safe(root,name)))
        write_absent(run/'prepared.json',encoded({'transaction_sha256':th,'approval_sha256':ah,'status':'prepared','time':time.time()}))
        try:
            checkpoint('prepared')
            for index,a in enumerate(transaction['new_environments']+transaction['retained_audit_copies']):
                handoff_check(root,approval,snapshot); verify(root,approval_pins); verify(root,transaction['files'])
                data = raw(safe(root,a['source_file'])); require(sha(data)==a['sha256'],'Addition drift')
                write_absent(run/f'intent-{index}.json',encoded(a))
                # Hard-link a fully fsynced temporary creates absent destination atomically.
                temp = run/f'payload-{index}'; write_absent(temp,data)
                dest = safe(root,a['destination']); require(not dest.exists(),'Destination appeared')
                os.link(temp,dest); fsync_directory(dest.parent); temp.unlink(); fsync_directory(run)
                write_absent(run/f'installed-{index}.json',encoded(a)); checkpoint('installed-'+str(index))
            handoff_check(root,approval,snapshot); verify(root,approval_pins); verify(root,transaction['files'])
            inventory_after = final_inventory(transaction)
            require(pool_inventory(root,transaction['pool_id'])==inventory_after,'Precommit inventory drift')
            for a in transaction['new_environments']+transaction['retained_audit_copies']: verify(root,{a['destination']:a['sha256']})
            checkpoint('before_report_commit')
            destination=safe(root,transaction['report_file']); require(sha(raw(destination))==transaction['report_before_sha256'],'Report drift')
            tmp=destination.with_name(destination.name+'.candidate-'+th+'.tmp')
            write_absent(tmp,encoded(transaction['report_after']))
            destination=safe(root,transaction['report_file'])
            require(sha(raw(destination))==transaction['report_before_sha256'],'Report drift during temporary write')
            os.replace(tmp,destination); fsync_directory(destination.parent)
            checkpoint('after_report_commit')
            verify(root,{transaction['report_file']:transaction['report_after_sha256']})
            verify(root,{n:h for n,h in transaction['files'].items() if n!=transaction['report_file']})
            verify(root,approval_pins); handoff_check(root,approval,snapshot)
            for a in transaction['new_environments']+transaction['retained_audit_copies']: verify(root,{a['destination']:a['sha256']})
            require(pool_inventory(root,transaction['pool_id'])==inventory_after,'Postcommit inventory drift')
            receipt={'schema':'candidate-publication-receipt/v1','status':'published_canonical_audits_pending','transaction_sha256':th,
                     'approval_sha256':ah,'report_sha256':transaction['report_after_sha256'],'inventory_after':inventory_after,
                     'canonical_admission':False,'goal_complete':False,'finished_at_unix':time.time(),'limitations':LIMITS}
            write_absent(final,encoded(receipt)); return receipt
        except BaseException as exc:
            write_absent(run/'needs_attention.json',encoded({'status':'needs_attention','error':repr(exc),
                'report_committed':sha(raw(safe(root,transaction['report_file'])))==transaction['report_after_sha256'],
                'canonical_admission':False,'instruction':'Do not auto-resume; preserve journal and obtain separate reviewed recovery.'}))
            raise


def main():
    p=argparse.ArgumentParser(description=__doc__); modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--reconcile',action='store_true'); modes.add_argument('--publish',action='store_true')
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--acceptance');p.add_argument('--acceptance-sha256');p.add_argument('--output')
    p.add_argument('--transaction');p.add_argument('--transaction-sha256');p.add_argument('--approval');p.add_argument('--approval-sha256')
    a=p.parse_args(); root=a.root.resolve()
    if a.reconcile:
        require(a.acceptance and a.acceptance_sha256 and a.output,'Reconciliation requires pinned acceptance and output')
        target=safe(root,a.output);require(target.parent==safe(root,BASE+'plans'),'Transaction must be a new file in plans/')
        tx=reconcile(root,a.acceptance,a.acceptance_sha256);write_absent(target,encoded(tx))
        print(json.dumps({'transaction':a.output,'sha256':sha(raw(target)),'publication':'not_applied'}));return
    require(a.transaction and a.transaction_sha256 and a.approval and a.approval_sha256,'Publication requires exact transaction and approval pins')
    print(json.dumps(publish(root,a.transaction,a.transaction_sha256,a.approval,a.approval_sha256)))


if __name__=='__main__':main()
