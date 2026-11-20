"""One fail-closed resolver for environment audit evidence.

Canonical baseline audits are never rewritten. Composite admission requires an
independently reviewed method and a hash-pinned, explicitly approved report.
Callers may compare the entire resolution against their saved catalog resolution.
"""
from __future__ import annotations
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

SCHEMA = 'environment-audit-resolution-v1'
VERSION = 'bindingdb-environments-v5'
TENFOLD_ERROR = 'source exact replicates disagree by more than tenfold'
FROZEN_RUNTIME_SHA = '914e2c5ad4f98e6539b6f796088b9d415c50066f2a3a1150d713dc2e6ed36fb4'
APPROVAL_MANIFEST = {
    'file': 'reports/measurement_precision_composite_approval.json',
    'sha256': 'b0dc87aa4ef66c08c98d77810e5753eca9a97a04af6841fe0830f1db991e2768',
}


class AuditEvidenceError(ValueError):
    pass


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _read(root, relative, role):
    if not isinstance(relative, str):
        raise AuditEvidenceError(f'{role} path must be a string')
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise AuditEvidenceError(f'{role} path is absent or outside the artifact root')
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise AuditEvidenceError(f'{role} JSON is missing or malformed') from exc
    if not isinstance(value, dict):
        raise AuditEvidenceError(f'{role} must be a JSON object')
    return value, {'role': role, 'file': str(path.relative_to(root)), 'sha256': sha(raw)}


def _section_passes(section):
    return isinstance(section, dict) and section.get('passed') is True and section.get('errors') == []


def _pin(root, item, role, *, runtime=False):
    if not isinstance(item, dict) or not isinstance(item.get('file'), str):
        raise AuditEvidenceError(f'Malformed {role} pin')
    path = (root / item['file']).resolve()
    if runtime:
        if item['file'] != '../pilot/medchem_env/runtime.py' or path != (root.parent / 'pilot/medchem_env/runtime.py').resolve():
            raise AuditEvidenceError('Unexpected frozen runtime path')
    elif not path.is_relative_to(root):
        raise AuditEvidenceError(f'{role} path escapes artifact root')
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise AuditEvidenceError(f'Missing {role} evidence') from exc
    if sha(raw) != item.get('sha256'):
        raise AuditEvidenceError(f'{role} evidence hash changed')
    return raw, {'role': role, 'file': item['file'], 'sha256': sha(raw)}


def _composite(root, values, pins):
    """Require a root-reviewed per-report allowlist, never a generic error waiver."""
    if not APPROVAL_MANIFEST:
        raise AuditEvidenceError('No reviewed supplemental admission is enabled')
    approval, approval_pin = _read(root, APPROVAL_MANIFEST['file'], 'method_approval')
    if approval_pin['sha256'] != APPROVAL_MANIFEST['sha256']:
        raise AuditEvidenceError('Method approval manifest hash changed')
    if (approval.get('schema_version') != 'measurement-precision-composite-approval/v1'
            or approval.get('status') != 'approved_for_explicit_reports'):
        raise AuditEvidenceError('No reviewed supplemental admission is enabled: integration approval pending')
    env, pool, baseline = (values[k] for k in ('environment', 'source_pool', 'baseline_audit'))
    eid = env['environment_id']; by_role = {p['role']: p for p in pins}
    allowed = [r for r in approval.get('approved_reports', []) if r.get('environment_id') == eid]
    if len(allowed) != 1:
        raise AuditEvidenceError('Supplement report is not explicitly allowlisted')
    entry = allowed[0]
    if entry.get('file') != 'audits/chemistry/measurement_precision/' + eid + '.measurement-precision.json':
        raise AuditEvidenceError('Unexpected supplemental report path')
    supplement, supplemental_pin = _read(root, entry['file'], 'measurement_supplement')
    if supplemental_pin['sha256'] != entry.get('sha256'):
        raise AuditEvidenceError('Allowlisted supplemental report hash changed')
    pins.extend([approval_pin, supplemental_pin])
    for role, key, expected_path in [('supplement_script', 'method_script', 'audits/chemistry/measurement_precision_supplement.py'),
                                     ('approved_canonical_validator', 'canonical_validator', 'src/validate_environments.py'),
                                     ('approved_runtime', 'runtime', '../pilot/medchem_env/runtime.py')]:
        if approval.get(key, {}).get('file') != expected_path:
            raise AuditEvidenceError('Unexpected approved method dependency path')
        _, pin = _pin(root, approval[key], role, runtime=key == 'runtime'); pins.append(pin)
    review_raw, review_pin = _pin(root, entry.get('independent_review', approval.get('independent_review')), 'independent_method_review'); pins.append(review_pin)
    try:
        review = json.loads(review_raw)
    except ValueError as exc:
        raise AuditEvidenceError('Independent review is malformed') from exc
    expected_hashes = {'supplement_sha256': approval['method_script']['sha256'],
                       'canonical_validator_sha256': by_role['canonical_validator']['sha256'],
                       'runtime_sha256': approval['runtime']['sha256'],
                       'environment_sha256': by_role['environment']['sha256'],
                       'baseline_audit_sha256': by_role['baseline_audit']['sha256']}
    if (review.get('verdict') != 'PASS' or review.get('production_files_unchanged') is not True
            or any(review.get(k) != v for k, v in expected_hashes.items())):
        raise AuditEvidenceError('Independent review does not approve this exact evidence')
    controls = approval.get('controls', [])
    if not controls:
        raise AuditEvidenceError('Method approval lacks provenance control evidence')
    for item in controls:
        raw, pin = _pin(root, item, 'method_controls'); pins.append(pin)
        control = json.loads(raw)
        if (control.get('passed') is not True or control.get('live_files_unchanged') is not True
                or control.get('supplement_sha256') != approval['method_script']['sha256']):
            raise AuditEvidenceError('Method provenance controls did not pass for this script')
    required = {'schema_version': 'exact-tenfold-measurement-supplement/v1', 'environment_id': eid,
                'environment': by_role['environment']['file'], 'environment_sha256': by_role['environment']['sha256'],
                'baseline_audit': by_role['baseline_audit']['file'], 'baseline_audit_sha256': by_role['baseline_audit']['sha256'],
                'input_file': by_role['source_pool']['file'], 'input_sha256': by_role['source_pool']['sha256'],
                'build_report': by_role['build_report']['file'], 'build_report_sha256': by_role['build_report']['sha256'],
                'baseline_validator_sha256': by_role['canonical_validator']['sha256'],
                'runtime_sha256': approval['runtime']['sha256'], 'supplement_path': approval['method_script']['file'],
                'supplement_sha256': approval['method_script']['sha256']}
    if approval.get('method_id') != required['schema_version'] or any(supplement.get(k) != v for k, v in required.items()):
        raise AuditEvidenceError('Supplement source, report, environment, baseline or method pins are stale')
    errors = baseline.get('measurements', {}).get('errors')
    if (baseline.get('passed') is not False or baseline.get('measurements', {}).get('passed') is not False
            or not isinstance(errors, list) or not errors
            or any(not isinstance(e, dict) or e.get('error') != TENFOLD_ERROR or not isinstance(e.get('node'), str) for e in errors)
            or supplement.get('baseline_measurement_errors') != errors
            or supplement.get('baseline_overall_passed') is not False
            or supplement.get('baseline_chemistry_passed') is not True or supplement.get('baseline_runtime_passed') is not True):
        raise AuditEvidenceError('Original baseline failure is outside the approved boundary case')
    if (supplement.get('passed') is not True or supplement.get('artifacts_unchanged_through_check') is not True
            or not _section_passes(supplement.get('measurements'))):
        raise AuditEvidenceError('Full supplemental measurement section did not pass')
    nodes = env['nodes']; node_map = {n['id']: n for n in nodes}; source_rows = {r['id']: r for r in pool['records']}
    if len(node_map) != len(nodes) or len(source_rows) != len(pool['records']):
        raise AuditEvidenceError('Duplicate node/source identity in composite evidence')
    embedded_count = 0
    for node in nodes:
        embedded = node.get('measurement', {}).get('source_records', [])
        if not embedded or sorted(r['id'] for r in embedded) != sorted(node.get('source_ids', [])):
            raise AuditEvidenceError('Embedded source identity coverage mismatch')
        if any(source_rows.get(r['id']) != r for r in embedded):
            raise AuditEvidenceError('Embedded source records differ from current input')
        embedded_count += len(embedded)
    required_counts = {'chemistry': {'nodes_checked': len(nodes), 'edges_checked': len(env['edges']),
                                     'original_source_structure_checks': embedded_count},
                       'runtime': {'observations_checked': len(nodes), 'successful_steps': len(nodes)-1,
                                   'public_edge_directions_checked': len(env['edges'])}}
    if supplement.get('required_baseline_coverage_counts') != required_counts:
        raise AuditEvidenceError('Supplement baseline coverage declaration is incomplete')
    for section, expected_counts in required_counts.items():
        if any(baseline[section].get('counts', {}).get(k) != v for k, v in expected_counts.items()):
            raise AuditEvidenceError('Original chemistry/runtime coverage is incomplete')
    mc = supplement['measurements'].get('counts', {})
    if (mc.get('nodes_checked') != len(nodes) or mc.get('raw_records_checked') != embedded_count
            or mc.get('exact_nodes', 0) + mc.get('censored_nodes', 0) != len(nodes)
            or supplement.get('embedded_rows_equal_current_input') != embedded_count):
        raise AuditEvidenceError('Supplemental full measurement coverage is incomplete')
    resolutions = supplement.get('resolved_baseline_errors', [])
    if len(resolutions) != len(errors) or len({e['node'] for e in errors}) != len(errors):
        raise AuditEvidenceError('Not every original measurement failure is uniquely resolved')
    for error, resolution in zip(errors, resolutions):
        if (resolution.get('node_id') != error['node'] or resolution.get('original_error') != TENFOLD_ERROR
                or resolution.get('exact_predicate_result') is not False or error['node'] not in node_map):
            raise AuditEvidenceError('Original failure resolution has the wrong node or predicate')
        lo, hi = Fraction(resolution['minimum_concentration_M']), Fraction(resolution['maximum_concentration_M'])
        ratio = Fraction(resolution['ratio_numerator'], resolution['ratio_denominator'])
        spread = resolution.get('legacy_float_spread')
        if (lo <= 0 or hi / lo != ratio or ratio != 10 or not isinstance(spread, (float, int))
                or isinstance(spread, bool) or not math.isfinite(spread) or spread <= 1):
            raise AuditEvidenceError('Original failure is not the documented exact tenfold boundary')
        exact_ids = []
        for r in node_map[error['node']]['measurement']['source_records']:
            value = r.get('value', r.get('value_nM', r.get('value_nm')))
            unit = r.get('unit', 'nM' if 'value_nM' in r or 'value_nm' in r else None)
            if value is not None and unit is not None and r.get('relation', '=') == '=':
                exact_ids.append(r['id'])
        if len(exact_ids) < 2 or resolution.get('exact_source_record_ids') != exact_ids:
            raise AuditEvidenceError('Boundary resolution source record IDs do not match')
    derivation = supplement.get('derivation', {})
    if (derivation.get('old_predicate') != 'if spread > 1:'
            or derivation.get('new_predicate') != 'if _exact_replicates_exceed_tenfold(records):'
            or derivation.get('source_replacement_count') != 1 or derivation.get('restored_AST_equals_original') is not True):
        raise AuditEvidenceError('Supplement derivation is not the one reviewed predicate replacement')
    archives = supplement.get('archives', {})
    for name, digest in [('baseline_failed_audit', by_role['baseline_audit']['sha256']),
                         ('baseline_validator', by_role['canonical_validator']['sha256']),
                         ('original_measurement_function', derivation.get('original_function_sha256')),
                         ('derived_measurement_function', derivation.get('derived_function_sha256'))]:
        _, pin = _pin(root, {'file': archives.get(name), 'sha256': digest}, 'archive_' + name); pins.append(pin)
    return {'mode': 'canonical_chemistry_runtime_plus_reviewed_measurements',
            'baseline_passed': False, 'baseline_measurements_passed': False,
            'original_measurement_errors': errors, 'effective_measurements': supplement['measurements'],
            'supplement_admission_status': supplement.get('admission_status'),
            'external_approval_status': approval['status'], 'resolved_baseline_errors': resolutions,
            'scope': 'Original chemistry/runtime PASS plus full exact-ratio measurement replay; original baseline remains failed.'}


def resolve_audit(root, *, environment_file, pool_file, report_file, audit_file,
                  version=VERSION, expected=None):
    """Resolve current source/report/environment/baseline bytes into one evidence result.

    Canonical and explicitly allowlisted composite evidence share this gate.
    The original baseline remains unchanged; setting a supplemental report's
    `passed` field cannot substitute for a current pinned external approval.
    """
    root = Path(root).resolve()
    values = {}; pins = []
    for role, name in [('environment', environment_file), ('source_pool', pool_file),
                       ('build_report', report_file), ('baseline_audit', audit_file)]:
        values[role], pin = _read(root, name, role); pins.append(pin)
    env, pool, report, baseline = (values[k] for k in ('environment', 'source_pool', 'build_report', 'baseline_audit'))
    hashes = {p['role']: p['sha256'] for p in pins}
    eid, pid = env.get('environment_id'), pool.get('pool_id')
    if (not isinstance(eid, str) or not isinstance(pid, str)
            or report.get('pool_id') != pid or env.get('metadata', {}).get('source_pool_id') != pid
            or baseline.get('environment_id') != eid):
        raise AuditEvidenceError('Environment/source/report/audit identities do not agree')
    expected_paths = {'environment': 'environments/' + eid + '.json',
                      'build_report': 'reports/pool_builds/' + pid + '.json',
                      'baseline_audit': 'audits/chemistry/full/' + eid + '.validation.json'}
    if any(p['file'] != expected_paths[p['role']] for p in pins if p['role'] in expected_paths):
        raise AuditEvidenceError('Unexpected environment/report/audit path')
    if pins[1]['file'] not in {'data/pools/' + pid + '.json', 'data/curated_pools/' + pid + '.json'}:
        raise AuditEvidenceError('Unexpected current source pool path')
    if report.get('input_file') != pins[1]['file'] or report.get('input_sha256') != hashes['source_pool']:
        raise AuditEvidenceError('Current source pool does not match the completed report')
    if (report.get('status') != 'complete' or report.get('computational_failures') != []
            or report.get('builder_version') != version or env['metadata'].get('builder_version') != version):
        raise AuditEvidenceError('Current build is not a completed matching-version build')
    entries = [e for e in report.get('environments', []) if e.get('environment_id') == eid]
    if (len(entries) != 1 or entries[0].get('file') != pins[0]['file']
            or entries[0].get('nodes') != len(env.get('nodes', []))
            or entries[0].get('edges') != len(env.get('edges', []))):
        raise AuditEvidenceError('Environment is absent from or inconsistent with the current report')
    validator = root / 'src/validate_environments.py'
    try:
        validator_hash = sha(validator.read_bytes())
    except OSError as exc:
        raise AuditEvidenceError('Canonical validator source is missing') from exc
    if baseline.get('sha256') != hashes['environment'] or baseline.get('validator_sha256') != validator_hash:
        raise AuditEvidenceError('Baseline environment or canonical-validator hash is stale')
    pins.append({'role': 'canonical_validator', 'file': 'src/validate_environments.py', 'sha256': validator_hash})
    _, runtime_pin = _pin(root, {'file': '../pilot/medchem_env/runtime.py', 'sha256': FROZEN_RUNTIME_SHA},
                          'current_frozen_runtime', runtime=True)
    pins.append(runtime_pin)
    if not _section_passes(baseline.get('chemistry')) or not _section_passes(baseline.get('runtime')):
        raise AuditEvidenceError('Canonical chemistry or runtime section did not pass')
    resolution = {'mode': 'canonical', 'baseline_passed': True, 'baseline_measurements_passed': True,
                  'original_measurement_errors': [], 'effective_measurements': baseline['measurements']}
    if baseline.get('passed') is not True or not _section_passes(baseline.get('measurements')):
        try:
            resolution = _composite(root, values, pins)
        except (KeyError, TypeError, ValueError, ZeroDivisionError, OSError) as exc:
            if isinstance(exc, AuditEvidenceError):
                raise
            raise AuditEvidenceError('Malformed or missing supplemental approval evidence: ' + str(exc)) from exc
    result = {'schema_version': SCHEMA, 'accepted': True,
              'environment_id': eid, 'pool_id': pid, 'baseline_passed': True,
              **resolution, 'evidence': pins,
              'runtime_evidence_basis': 'Current runtime matches the known frozen version pinned by the production run; the historical canonical baseline does not itself store a runtime hash.',
              'resolver_sha256': sha(Path(__file__).read_bytes())}
    if expected is not None and result != expected:
        raise AuditEvidenceError('Audit evidence resolution differs from the catalog snapshot')
    # Close simple concurrent-replacement windows for these source artifacts.
    if any(sha((root / pin['file']).read_bytes()) != pin['sha256'] for pin in pins):
        raise AuditEvidenceError('Audit evidence changed during resolution')
    return result
