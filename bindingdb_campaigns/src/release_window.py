"""Snapshot/compare an explicitly declared release window; never scientific admission.

Run only with quiescent producers/auditors, after refreshing catalog/provenance:
  release_window.py snapshot --root bindingdb_campaigns --output reports/release_window/before.json
  # Run the existing audit_release_integrity.py separately.
  release_window.py snapshot --root bindingdb_campaigns --output reports/release_window/after.json
  release_window.py compare --before .../before.json --after .../after.json --output .../comparison.json

Two identical endpoints cannot establish quiescence, absence of transient changes,
scientific correctness, source completeness, or goal completion. The existing
closure checker and independent review remain separate required gates. Only the
one predeclared generated release receipt is exempt from stable-byte comparison;
its final bytes are bound separately. No jobs are launched and no inputs edited.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fnmatch
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys

SCHEMA = 'release-window-snapshot/v1'
COMPARE_SCHEMA = 'release-window-comparison/v1'
SCOPE_SCHEMA = 'release-window-scope/v1'
POLICY = 'structured-local-references/v1'
PROTECTED = ('data/pools/', 'data/curated_pools/', 'reports/pool_builds/',
             'environments/', 'audits/chemistry/full/')
PREFIXES = ('src/', 'data/', 'reports/', 'audits/', 'graphs/', 'environments/',
            'retired/', '../pilot/', 'bindingdb_campaigns/', './', '/')
EXTENSIONS = ('.json', '.json.gz', '.jsonl', '.py', '.py.txt', '.pdf', '.html',
              '.png', '.svg', '.jpg', '.jpeg', '.tsv', '.csv', '.txt', '.zip')
HASH = re.compile(r'^[0-9a-f]{64}$')
LIMITATION = ('Stability of explicitly enumerated file sets and sampled bytes only. '
              'Requires independently established producer/auditor quiescence and the existing '
              'release-integrity checker. Does not prove scientific validity, source completeness, '
              'goal completion, or absence of a transient change and reversion between reads. '
              'Stored scientific assertions and historical hash claims are not revalidated. '
              'Reference closure covers structured local links under the recorded policy; '
              'free-text mentions, remote URLs, Python imports and raw acquisition payloads are '
              'not inferred. Governing code is explicitly inventoried, not import-resolved.')


class StabilityError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise StabilityError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f'duplicate JSON key: {key}')
        result[key] = value
    return result


def decode(raw):
    try:
        return json.loads(raw, object_pairs_hook=unique_object,
                          parse_constant=lambda x: (_ for _ in ()).throw(StabilityError('nonfinite JSON')))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise StabilityError(f'malformed JSON: {exc}') from exc


def stamp():
    return datetime.now(timezone.utc).isoformat()


def relative_name(value):
    require(isinstance(value, str) and value and '\\' not in value, 'invalid relative path')
    p = PurePosixPath(value)
    require(not p.is_absolute() and all(x not in ('..', '.') for x in p.parts)
            and str(p) == value, f'noncanonical/escaping relative path: {value}')
    return value


def validate_scope(scope):
    require(isinstance(scope, dict) and scope.get('schema') == SCOPE_SCHEMA, 'invalid scope schema')
    required_keys = {'schema', 'reference_policy', 'collections', 'required', 'external_files',
                     'utility_outputs', 'generated_outputs', 'reference_exclusions', 'limitations'}
    require(set(scope) == required_keys, 'unknown/missing scope fields')
    require(scope['reference_policy'] == POLICY, 'unsupported reference policy')
    require(isinstance(scope['limitations'], list), 'scope limitations must be explicit')
    for key in ('collections', 'required', 'external_files', 'utility_outputs', 'generated_outputs', 'reference_exclusions'):
        require(isinstance(scope[key], list), f'scope {key} must be a list')
    seen = set()
    for row in scope['collections']:
        require(isinstance(row, dict) and set(row) == {'name', 'glob', 'min_files'}, 'invalid collection')
        relative_name(row['glob'])
        require(isinstance(row['name'], str) and row['name'] not in seen, 'duplicate/invalid collection name')
        require(type(row['min_files']) is int and row['min_files'] >= 0, 'invalid min_files')
        seen.add(row['name'])
    for key in ('required', 'utility_outputs', 'generated_outputs'):
        require(all(isinstance(p, str) for p in scope[key]), f'invalid {key} entry')
        require(len(scope[key]) == len(set(scope[key])), f'duplicate {key}')
        for path in scope[key]:
            relative_name(path)
            require(not any(c in path for c in '*?[]'), f'nonliteral {key} path')
    require(len(scope['generated_outputs']) == 1 and scope['generated_outputs'][0] ==
            'audits/chemistry/audit_release_integrity.json', 'only the exact release receipt may be generated')
    outputs = scope['utility_outputs'] + scope['generated_outputs']
    require(len(outputs) == len(set(outputs)), 'conflicting output declarations')
    for path in outputs:
        require(path not in scope['required'] and not path.startswith(PROTECTED), 'output overlaps required/tracked category')
    for ext in scope['external_files']:
        require(isinstance(ext, str) and ext.startswith('../pilot/medchem_env/') and
                '..' not in PurePosixPath(ext).parts[1:] and ext.endswith('.py'), 'invalid external allowlist')
    require(len(scope['external_files']) == len(set(scope['external_files'])), 'duplicate external allowlist')
    for rule in scope['reference_exclusions']:
        fields = {'document', 'pointer', 'value', 'reason'}
        require(isinstance(rule, dict) and set(rule) in (fields, fields | {'disposition'})
                and all(isinstance(v, str) and v for v in rule.values()), 'invalid reference exclusion')
        if 'disposition' in rule:
            require(rule['disposition'] == 'external_documentation_only', 'unknown reference disposition')
            relative_name(rule['document'])
            require(rule['document'].endswith('.json') and rule['pointer'].startswith('/')
                    and not any(c in rule[k] for k in ('document','pointer','value') for c in '*?[]'),
                    'documentation disposition must use exact document/pointer/reference')
            value = PurePosixPath(rule['value'])
            require(value.is_absolute() and '..' not in value.parts and str(value) == rule['value']
                    and rule['value'].endswith('/SKILL.md') and '\\' not in rule['value'],
                    'documentation disposition requires a literal absolute SKILL.md reference')
    return scope


def secure(root, value, *, owner=None, external=(), must_exist=True, allow_directory=False):
    """Resolve an explicit reference, allowing only exact declared external code files.

    No symlinks are accepted, including ones that happen to point within the root.
    Relative bare filenames resolve next to the referring JSON; prefixed paths use root.
    """
    require(isinstance(value, str) and value and '\x00' not in value and '\\' not in value, 'invalid file reference')
    if value.startswith(root.name + '/'):
        value = value[len(root.name) + 1:]
    p = Path(value)
    if not p.is_absolute():
        base = root if owner is None or value.startswith(PREFIXES) else owner.parent
        p = base / p
    lexical = Path(os.path.abspath(p))
    allowed_external = {Path(os.path.abspath(root / x)) for x in external}
    require(lexical.is_relative_to(root) or lexical in allowed_external, f'path escapes scope: {value}')
    for part in (lexical, *lexical.parents):
        require(not part.is_symlink(), f'symlink in scope path: {part}')
    if must_exist:
        require(lexical.is_file() or (allow_directory and lexical.is_dir()), f'missing required file: {lexical}')
    return lexical


def fingerprint(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def read_stable(path, *, capture=False):
    """Hash one regular file, detecting replace/write races before and after the read."""
    try:
        before = path.lstat()
        require(stat.S_ISREG(before.st_mode), f'not a regular file: {path}')
        chunks = [] if capture else None
        h = hashlib.sha256()
        with path.open('rb') as handle:
            opened = os.fstat(handle.fileno())
            require(fingerprint(opened) == fingerprint(before), f'file replaced before read: {path}')
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                h.update(chunk)
                if capture:
                    chunks.append(chunk)
            after_handle = os.fstat(handle.fileno())
        after = path.lstat()
        require(fingerprint(before) == fingerprint(after_handle) == fingerprint(after), f'file changed during read: {path}')
        return {'sha256': h.hexdigest(), 'bytes': before.st_size}, (b''.join(chunks) if capture else None), fingerprint(after)
    except OSError as exc:
        raise StabilityError(f'file read failed: {path}: {exc}') from exc


def pathlike(value, pointer=''):
    if not isinstance(value, str) or not value or value.startswith(('https://', 'http://', 'doi:', 'data:')):
        return False
    if value.startswith(PREFIXES):
        return True
    leaf = pointer.rsplit('/', 1)[-1].lower()
    if leaf in ('file', 'path', 'filename') or leaf.endswith(('_file', '_path')):
        return True
    # Bare asset filenames are supported in file/path/evidence/archive fields.
    return (value.endswith(EXTENSIONS) and '\n' not in value and
            any(word in pointer.lower() for word in ('file', 'path', 'evidence', 'archive', 'asset', 'review', 'image')))


def references(obj, pointer='', historical_origin=None):
    """Follow local links, with explicit archival schemas retaining logical origins.

    An archive is byte evidence for a historical state. Its internal old paths
    are not reinterpreted as dependencies on the repaired present-day state.
    """
    if isinstance(obj, dict):
        retirement = isinstance(obj.get('file'), str) and isinstance(obj.get('archive_destination'), str)
        for key, value in obj.items():
            child = pointer + '/' + key.replace('~', '~0').replace('/', '~1')
            if retirement and key == 'file':
                continue
            if retirement and key == 'archive_destination':
                yield child, value, True, obj['file']
                continue
            wrapped = isinstance(value, dict) and isinstance(value.get('archived_file'), str)
            if pathlike(key, pointer) and not wrapped:
                yield child + '/@key', key, False, None
            origin = key if wrapped else historical_origin
            yield from references(value, child, origin)
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from references(value, pointer + '/' + str(i), historical_origin)
    elif pathlike(obj, pointer):
        archival = (pointer.rsplit('/', 1)[-1] in ('archived_file', 'backup_directory')
                    or '/archives/' in pointer)
        yield pointer, obj, archival, historical_origin if archival else None


def directory_inventory(root, directory, scope):
    members = []
    for path in directory.rglob('*'):
        require(not path.is_symlink(), f'symlink in evidence directory: {path}')
        if path.is_file():
            members.append(os.path.relpath(secure(root, str(path), external=scope['external_files']), root))
    return sorted(members)


def inventory(root, scope):
    outputs = set(scope['utility_outputs'] + scope['generated_outputs'])
    paths, memberships = set(), {}
    for row in scope['collections']:
        found = set()
        for p in root.glob(row['glob']):
            require(not p.is_symlink(), f'symlink in inventory: {p}')
            if p.is_dir():
                continue
            rel = p.relative_to(root).as_posix()
            if rel in outputs:
                continue
            found.add(secure(root, rel, external=scope['external_files']))
        require(len(found) >= row['min_files'], f'empty/incomplete collection: {row["name"]}')
        memberships[row['name']] = sorted(p.relative_to(root).as_posix() for p in found)
        paths.update(found)
    for rel in scope['required'] + scope['external_files']:
        paths.add(secure(root, rel, external=scope['external_files']))
    return paths, memberships


def snapshot(root, scope_file, output):
    root = Path(root).absolute()
    require(root.is_dir() and not root.is_symlink(), 'invalid root')
    scope_file = secure(root, str(scope_file), must_exist=True)
    scope_meta, scope_raw, _ = read_stable(scope_file, capture=True)
    scope = validate_scope(decode(scope_raw))
    output = secure(root, str(output), must_exist=False)
    output_rel = output.relative_to(root).as_posix()
    require(output_rel in scope['utility_outputs'], 'snapshot output must be predeclared in scope')
    require(not output.exists(), 'refusing to overwrite an existing snapshot/output')
    started = stamp()
    paths, collections = inventory(root, scope)
    utility_file = secure(root, 'src/release_window.py')
    require(read_stable(utility_file)[0] == read_stable(Path(__file__))[0], 'utility differs from root source copy')
    paths.update((scope_file, utility_file))
    files, signatures, links, excluded, directories = {}, {}, set(), set(), {}
    scanned_json = set()
    pending = {p: True for p in paths}
    output_names = set(scope['utility_outputs'] + scope['generated_outputs'])
    while pending:
        path, parse_links = pending.popitem()
        rel = os.path.relpath(path, root)
        if rel in files and (not parse_links or rel in scanned_json or path.suffix != '.json'):
            continue
        metadata, raw, signature = read_stable(path, capture=parse_links and path.suffix == '.json')
        if rel in files:
            require(files[rel] == metadata and signatures[rel] == signature, f'file changed during traversal: {rel}')
        files[rel] = metadata
        signatures[rel] = signature
        if raw is None or path == scope_file:
            continue
        scanned_json.add(rel)
        obj = decode(raw)
        for pointer, ref, archival, historical_origin in references(obj):
            # External methodology documentation is not release evidence. Only
            # exact predeclared document/pointer/value triples bypass resolution.
            documentation = [i for i, rule in enumerate(scope['reference_exclusions']) if
                             rule.get('disposition') == 'external_documentation_only' and
                             (rel, pointer, ref) == (rule['document'], rule['pointer'], rule['value'])]
            if documentation:
                excluded.add((rel, pointer, ref, documentation[0]))
                continue
            # Canonicalize root prefixes for declared raw-payload exclusions.
            # A traversal is never exempted by an exclusion.
            require('..' not in PurePosixPath(ref).parts or ref in scope['external_files'], f'escaping dependency reference: {ref}')
            if Path(ref).is_absolute():
                require(Path(ref).is_relative_to(root) or Path(ref) in {Path(os.path.abspath(root / x)) for x in scope['external_files']}, f'path escapes scope: {ref}')
            normalized_ref = ref
            if ref.startswith(str(root) + '/'):
                normalized_ref = ref[len(str(root)) + 1:]
            elif ref.startswith(root.name + '/'):
                normalized_ref = ref[len(root.name) + 1:]
            matches = [i for i, rule in enumerate(scope['reference_exclusions']) if
                       'disposition' not in rule and fnmatch.fnmatchcase(rel, rule['document']) and fnmatch.fnmatchcase(pointer, rule['pointer'])
                       and (fnmatch.fnmatchcase(ref, rule['value']) or fnmatch.fnmatchcase(normalized_ref, rule['value']))]
            if matches:
                excluded.add((rel, pointer, ref, matches[0]))
                continue
            target = secure(root, ref, owner=path, external=scope['external_files'], allow_directory=True)
            target_rel = os.path.relpath(target, root)
            require(target_rel not in output_names, f'dependency conflicts with generated/utility output: {rel}:{pointer}')
            links.add((rel, pointer, ref, target_rel, archival, historical_origin or ''))
            if target.is_dir():
                require(not any(name == target_rel or name.startswith(target_rel + '/') for name in output_names), 'evidence directory overlaps an output location')
                members = directory_inventory(root, target, scope)
                require(not output_names.intersection(members), 'evidence directory contains a generated/utility output')
                if target_rel in directories:
                    require(directories[target_rel] == members, 'evidence directory changed during traversal')
                directories[target_rel] = members
                targets = [root / name for name in members]
            else:
                targets = [target]
            for member in targets:
                pending[member] = pending.get(member, False) or not archival
    # The scope is configuration, not a graph of dependencies on its wildcard declarations.
    # Its exact bytes were included above; its references are handled specially below.
    final_paths, final_collections = inventory(root, scope)
    require(collections == final_collections, 'file inventory changed during snapshot')
    require(final_paths <= {Path(os.path.abspath(root / name)) for name in files}, 'new inventory entries during snapshot')
    for rel, metadata in files.items():
        path = secure(root, rel, external=scope['external_files'])
        check, _, signature = read_stable(path)
        require(metadata == check and signature == signatures[rel], f'file changed across snapshot: {rel}')
    require(inventory(root, scope)[1] == collections, 'file inventory changed during final recheck')
    for name, members in directories.items():
        require(directory_inventory(root, root / name, scope) == members, f'evidence directory changed during snapshot: {name}')
    require(read_stable(scope_file)[0] == scope_meta, 'scope changed during snapshot')
    stable_inodes = {sig[:2] for sig in signatures.values()}
    for rel in scope['utility_outputs'] + scope['generated_outputs']:
        p = secure(root, rel, external=scope['external_files'], must_exist=False)
        if p.exists():
            require(fingerprint(p.stat())[:2] not in stable_inodes, f'output aliases stable artifact: {rel}')
    generated = {}
    for rel in scope['generated_outputs']:
        p = secure(root, rel, external=scope['external_files'], must_exist=False)
        generated[rel] = read_stable(p)[0] if p.exists() else None
    result = {'schema': SCHEMA, 'started_utc': started, 'finished_utc': stamp(), 'root': str(root),
              'scope': scope, 'scope_sha256': digest(canonical(scope)), 'scope_file': os.path.relpath(scope_file, root),
              'scope_file_sha256': scope_meta['sha256'], 'utility_sha256': read_stable(Path(__file__))[0]['sha256'],
              'files': dict(sorted(files.items())), 'collections': collections,
              'dependencies': [dict(zip(('document', 'pointer', 'reference', 'resolved', 'archival', 'historical_original'), row)) for row in sorted(links)],
              'dependency_directories': directories,
              'excluded_references': [dict(zip(('document', 'pointer', 'reference', 'rule'), row)) for row in sorted(excluded)],
              'generated_outputs': generated, 'output_file': output_rel,
              'stability_scope_only': True, 'limitation': LIMITATION}
    validate_snapshot(result)
    write_new(output, result)
    return result


def file_metadata(value):
    return (isinstance(value, dict) and set(value) == {'sha256', 'bytes'} and
            isinstance(value['sha256'], str) and HASH.fullmatch(value['sha256']) is not None and
            type(value['bytes']) is int and value['bytes'] >= 0)


def validate_snapshot(doc):
    require(isinstance(doc, dict) and doc.get('schema') == SCHEMA, 'invalid snapshot schema')
    fields = {'schema','started_utc','finished_utc','root','scope','scope_sha256','scope_file','scope_file_sha256',
              'utility_sha256','files','collections','dependencies','dependency_directories','excluded_references','generated_outputs',
              'output_file','stability_scope_only','limitation'}
    require(set(doc) == fields and doc['stability_scope_only'] is True and doc['limitation'] == LIMITATION,
            'malformed snapshot fields/claims')
    scope = validate_scope(doc['scope'])
    require(doc['scope_sha256'] == digest(canonical(scope)), 'scope digest mismatch')
    require(isinstance(doc['root'], str) and Path(doc['root']).is_absolute(), 'invalid snapshot root')
    for key in ('scope_file_sha256', 'utility_sha256'):
        require(isinstance(doc[key], str) and HASH.fullmatch(doc[key]), f'invalid {key}')
    try:
        start, finish = (datetime.fromisoformat(doc[k]) for k in ('started_utc','finished_utc'))
        require(start.utcoffset() == finish.utcoffset() == timezone.utc.utcoffset(None) and finish >= start, 'invalid snapshot times')
    except (ValueError, TypeError):
        raise StabilityError('invalid snapshot timestamps')
    require(isinstance(doc['files'], dict) and doc['files'], 'empty/invalid file map')
    for path, meta in doc['files'].items():
        require(path in scope['external_files'] or relative_name(path), 'invalid file path')
        require(file_metadata(meta), f'invalid file digest: {path}')
    require(doc['output_file'] in scope['utility_outputs'], 'undeclared snapshot output')
    excluded = set(scope['utility_outputs'] + scope['generated_outputs'])
    require(not excluded.intersection(doc['files']), 'generated/self-output in stable files')
    require(set(scope['required'] + scope['external_files']) <= set(doc['files']), 'missing required dependency')
    relative_name(doc['scope_file'])
    require('src/release_window.py' in doc['files'] and doc['files']['src/release_window.py']['sha256'] == doc['utility_sha256'], 'utility code unbound')
    require(doc['scope_file'] in doc['files'] and doc['files'][doc['scope_file']]['sha256'] == doc['scope_file_sha256'], 'scope file unbound')
    require(isinstance(doc['collections'], dict) and set(doc['collections']) == {x['name'] for x in scope['collections']}, 'invalid collections')
    for row in scope['collections']:
        members = doc['collections'][row['name']]
        require(isinstance(members, list) and members == sorted(set(members)) and len(members) >= row['min_files'], 'invalid collection members')
        require(set(members) <= set(doc['files']), 'unbound collection member')
    require(isinstance(doc['dependencies'], list) and isinstance(doc['excluded_references'], list)
            and isinstance(doc['dependency_directories'], dict), 'invalid dependency inventory')
    for directory, members in doc['dependency_directories'].items():
        relative_name(directory)
        require(isinstance(members, list) and members == sorted(set(members)) and set(members) <= set(doc['files']), 'invalid evidence directory members')
        require(all(p.startswith(directory + '/') for p in members), 'evidence directory member escapes directory')
    for row in doc['dependencies']:
        require(isinstance(row, dict) and set(row) == {'document','pointer','reference','resolved','archival','historical_original'} and
                all(isinstance(row[k], str) for k in ('document','pointer','reference','resolved','historical_original')) and
                type(row['archival']) is bool and row['document'] in doc['files'] and
                (row['resolved'] in doc['files'] or row['resolved'] in doc['dependency_directories']), 'unresolved/malformed recorded dependency')
    for row in doc['excluded_references']:
        require(isinstance(row, dict) and set(row) == {'document','pointer','reference','rule'} and
                type(row['rule']) is int and 0 <= row['rule'] < len(scope['reference_exclusions']) and
                row['document'] in doc['files'], 'invalid reference exclusion record')
        rule = scope['reference_exclusions'][row['rule']]
        if rule.get('disposition') == 'external_documentation_only':
            require((row['document'], row['pointer'], row['reference']) ==
                    (rule['document'], rule['pointer'], rule['value']), 'inexact documentation exclusion record')
    require(isinstance(doc['generated_outputs'], dict) and set(doc['generated_outputs']) == set(scope['generated_outputs']), 'invalid generated output scope')
    for value in doc['generated_outputs'].values():
        require(value is None or file_metadata(value), 'invalid generated output digest')
    return doc


def compare(before, after):
    validate_snapshot(before)
    validate_snapshot(after)
    for key in ('root', 'scope', 'scope_sha256', 'scope_file', 'scope_file_sha256', 'utility_sha256'):
        require(before[key] == after[key], f'incompatible snapshots: {key}')
    require(before['output_file'] != after['output_file'], 'same snapshot used twice')
    require(datetime.fromisoformat(before['finished_utc']) <= datetime.fromisoformat(after['started_utc']), 'overlapping/reversed snapshots')
    old, new = before['files'], after['files']
    added, removed = sorted(new.keys() - old.keys()), sorted(old.keys() - new.keys())
    changed = sorted(k for k in old.keys() & new.keys() if old[k] != new[k])
    for path, value in after['generated_outputs'].items():
        require(value is not None, f'missing generated final release receipt: {path}')
    scope_changed = {k: before[k] != after[k] for k in ('collections','dependencies','dependency_directories','excluded_references')}
    stable = not (added or removed or changed or any(scope_changed.values()))
    return {'schema': COMPARE_SCHEMA, 'created_utc': stamp(), 'stable': stable,
            'added_files': added, 'removed_files': removed, 'changed_files': changed,
            'changed_reference_or_inventory_sections': [k for k,v in scope_changed.items() if v],
            'stable_file_count': len(new), 'scope_sha256': after['scope_sha256'],
            'generated_release_outputs_final': after['generated_outputs'],
            'generated_release_output_note': 'Exact predeclared path excluded from stable-byte comparison. Final digest bound here; content correctness and PASS status require the separate closure gate.',
            'scientific_admission_performed': False, 'limitation': LIMITATION}


def write_new(path, doc):
    """Create only the requested output; never overwrite an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not any(p.is_symlink() for p in (path, *path.parents)), 'output symlink or parent alias')
    raw = json.dumps(doc, indent=2, sort_keys=True, allow_nan=False).encode() + b'\n'
    # O_EXCL avoids replacing a file created between validation and publication.
    with path.open('xb') as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    snap = commands.add_parser('snapshot')
    snap.add_argument('--root', type=Path, required=True)
    snap.add_argument('--scope', default='src/release_window_scope.json')
    snap.add_argument('--output', required=True)
    comp = commands.add_parser('compare')
    comp.add_argument('--before', type=Path, required=True)
    comp.add_argument('--after', type=Path, required=True)
    comp.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == 'snapshot':
            result = snapshot(args.root, args.scope, args.output)
            print(json.dumps({'snapshot': str(args.output), 'stable_files': len(result['files']), 'stability_scope_only': True}))
            return 0
        bmeta, braw, _ = read_stable(args.before, capture=True)
        ameta, araw, _ = read_stable(args.after, capture=True)
        before, after = decode(braw), decode(araw)
        result = compare(before, after)
        root = Path(after['root'])
        output = secure(root, str(args.output.absolute()), must_exist=False)
        require(output.relative_to(root).as_posix() in after['scope']['utility_outputs'], 'comparison output not predeclared')
        require(output not in (args.before.absolute(), args.after.absolute()), 'comparison would overwrite snapshot')
        result['before_snapshot'] = {'file': str(args.before.absolute()), **bmeta}
        result['after_snapshot'] = {'file': str(args.after.absolute()), **ameta}
        write_new(output, result)
        print(json.dumps({'stable': result['stable'], 'output': str(output), 'scientific_admission_performed': False}))
        return 0 if result['stable'] else 1
    except (StabilityError, OSError) as exc:
        print(json.dumps({'error': str(exc), 'stable': False, 'scientific_admission_performed': False}), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
