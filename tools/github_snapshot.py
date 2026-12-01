"""Stage project source and build credential-screened GitHub release bundles.

Original project files and frozen run evidence are never edited. Archive paths
are relative to the working project's root; installed software, credentials,
Git internals, private Codex homes and scratch build copies are excluded.
"""
from __future__ import annotations

import argparse
import fcntl
from collections import Counter
import multiprocessing
import hashlib
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import time
import zipfile

SKIP_DIRS = {'.git', 'node_modules', '__pycache__', '.pytest_cache', '.mypy_cache',
             '.ruff_cache', '.cache', 'site-packages', 'dist-packages', '.benchmark-codex-state'}
SECRET_NAMES = {'auth.json', 'credentials.json', 'credential.json', 'llmproxy-key',
                '.env', 'cookies.json', 'cookies.sqlite', '.netrc', '.npmrc',
                'id_rsa', 'id_ed25519', 'accessTokens.json'}
EXT = {'.py', '.sh', '.bash', '.js', '.mjs', '.ts', '.tsx', '.jsx', '.css', '.html',
       '.toml', '.yaml', '.yml', '.slurm', '.jinja', '.j2', '.ipynb'}
CODE_DIRS = {'src', 'tests', 'scripts', 'tools', 'medchem_env', 'vendor',
             'source', 'panel',
             'pocket_explorer', 'environment_viewer', 'bindingdb_audit_viewer',
             'exact_jump_viewer', 'mimo_viewer'}
PATTERNS = [
    ('private_key', re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')),
    ('github_token', re.compile(rb'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b')),
    ('openai_token', re.compile(rb'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}\b')),
    ('aws_access_key', re.compile(rb'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b')),
    ('bearer_token', re.compile(rb'(?i)\bBearer[ \t]+[A-Za-z0-9_.-]{40,}')),
]
MARKERS = {
    'private_key': (b'-----BEGIN ',),
    'github_token': (b'ghp_', b'gho_', b'ghu_', b'ghs_', b'ghr_', b'github_pat_'),
    'openai_token': (b'sk-',),
    'aws_access_key': (b'AKIA', b'ASIA'),
    'bearer_token': (b'bearer',),
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def excluded_name(name, directory=False):
    low = name.lower()
    if directory:
        return (name in SKIP_DIRS or 'venv' in low or low.endswith('.egg-info')
                or ('codex' in low and any(x in low for x in ('state', 'home'))))
    return (name in SECRET_NAMES or name.endswith(('.pem', '.key', '.pyc', '.pyo', '.lock'))
            or name == '.DS_Store' or low.startswith('.env.'))


def known_secrets(root):
    values = []
    p = root / 'llmproxy-key'
    if p.exists():
        v = p.read_bytes().strip()
        if len(v) >= 12:
            values.append(v)
    for k, v in os.environ.items():
        if any(x in k for x in ('API_KEY', 'ACCESS_TOKEN', 'SECRET_ACCESS_KEY')) and len(v) >= 16:
            values.append(v.encode())
    return values


def private_archive_path(parts):
    """Keep original source archives with harmless cache/resource-fork entries.

    Credential files and embedded installed/private runtimes still exclude an
    archive. A .DS_Store entry alone does not justify losing a source dataset.
    """
    for i, name in enumerate(parts):
        low = name.lower()
        if (name in SECRET_NAMES or name.endswith(('.pem', '.key'))
                or (low.startswith('.env.') and not low.endswith(('.example', '.sample')))):
            return True
        if i < len(parts) - 1 and (name in {'node_modules', '.codex'} or 'venv' in low
                or ('codex' in low and any(x in low for x in ('state', 'home')))):
            return True
    return False


def scan_stream(f, secrets):
    tail = b''
    for block in iter(lambda: f.read(2 * 1024 * 1024), b''):
        data = tail + block
        if any(s in data for s in secrets):
            return 'known_credential'
        for label, pattern in PATTERNS:
            search_data = data.lower() if label == 'bearer_token' else data
            for marker in MARKERS[label]:
                position = search_data.find(marker)
                while position >= 0:
                    if pattern.search(data, max(0, position - 1), position + 1024):
                        return label
                    position = search_data.find(marker, position + len(marker))
        tail = data[-512:]
    return None


def scan(path, secrets, nested=True):
    with path.open('rb') as f:
        reason = scan_stream(f, secrets)
    if reason or not nested:
        return reason
    if path.name.endswith('.gz') and not path.name.endswith('.tar.gz'):
        try:
            with gzip.open(path, 'rb') as f:
                return scan_stream(f, secrets)
        except (OSError, EOFError):
            return 'unreadable_prebuilt_archive'
    # Prebuilt archives are inspected without extracting files or following links.
    if path.name.endswith(('.zip', '.tar.gz', '.tgz', '.tar')):
        try:
            if path.suffix == '.zip':
                with zipfile.ZipFile(path) as z:
                    for item in z.infolist():
                        parts = Path(item.filename).parts
                        if private_archive_path(parts):
                            return 'archive_contains_excluded_path'
                        if not item.is_dir():
                            with z.open(item) as f:
                                if scan_stream(f, secrets):
                                    return 'archive_contains_credential'
            else:
                with tarfile.open(path, 'r|*') as t:
                    for item in t:
                        parts = Path(item.name).parts
                        if not parts:
                            continue
                        if private_archive_path(parts):
                            return 'archive_contains_excluded_path'
                        if item.isfile():
                            with t.extractfile(item) as f:
                                if scan_stream(f, secrets):
                                    return 'archive_contains_credential'
        except (tarfile.TarError, zipfile.BadZipFile, RuntimeError, EOFError):
            return 'unreadable_prebuilt_archive'
    return None


def walk(root, excluded_roots, excluded_paths=()):
    for base, dirs, names in os.walk(root, followlinks=False):
        base = Path(base)
        for d in list(dirs):
            p = base / d
            if (p in excluded_paths or excluded_name(d, True) or p.is_symlink() or (p / 'pyvenv.cfg').exists()
                    or (base == root and d in excluded_roots)):
                dirs.remove(d)
        for name in sorted(names):
            p = base / name
            if not p.is_symlink() and not excluded_name(name) and p.is_file():
                yield p


def stage(root, repo, out):
    secrets = known_secrets(root)
    candidates = {}
    for d in root.iterdir():
        if not d.is_dir() or d.name in {'medchem-rl', 'output', 'research', 'handoff', 'tmp'} or d.name.startswith('.'):
            continue
        for p in d.iterdir():
            if p.is_file() and (p.suffix in EXT or p.name.startswith(('README', 'requirements'))
                    or p.name in {'configuration.json', 'experiment.json', 'lineage.json', 'model.json'}):
                candidates[p.relative_to(root)] = p
            elif p.is_dir() and p.name in CODE_DIRS:
                for q in walk(p, set()):
                    if (q.suffix in EXT or q.name.startswith(('README', 'requirements'))
                            or (p.name in {'source', 'panel'} and q.suffix == '.json')):
                        candidates[q.relative_to(root)] = q
    # This implementation lives in the repository; do not replace it from root.
    candidates.pop(Path('tools/github_snapshot.py'), None)
    # Keep the latest Sites source as an ordinary directory, without nested Git.
    site = root / 'output/multienv-astra-light-20261130-menin/viewer-site'
    for p in walk(site, set()):
        candidates[Path('viewers/multienv') / p.relative_to(site)] = p
    for d in (root / 'output').glob('multienv*'):
        if d.is_dir():
            for p in walk(d, set()):
                if 'viewer-site' not in p.relative_to(d).parts:
                    candidates[p.relative_to(root)] = p
        elif d.is_file():
            candidates[d.relative_to(root)] = d
    imported, conflicts, rejected, deferred = [], [], [], []
    for rel, src in sorted(candidates.items()):
        if src.stat().st_size >= 100 * 1024 ** 2:
            deferred.append(str(rel))
            continue
        reason = scan(src, secrets)
        if reason:
            rejected.append({'path': str(rel), 'reason': reason})
            continue
        dst = repo / rel
        if dst.exists() and src.read_bytes() == dst.read_bytes():
            continue
        if dst.exists():
            old = subprocess.run(['git', 'show', 'HEAD:' + str(rel)], cwd=repo, capture_output=True)
            if old.returncode == 0 and dst.read_bytes() != old.stdout:
                # Preserve checkout edits and merge only when Git finds no conflict.
                import tempfile
                with tempfile.TemporaryDirectory() as td:
                    b = Path(td) / 'base'; b.write_bytes(old.stdout)
                    merged = subprocess.run(['git', 'merge-file', '-p', str(dst), str(b), str(src)], capture_output=True)
                    if merged.returncode:
                        conflicts.append(str(rel)); continue
                    dst.write_bytes(merged.stdout)
                    imported.append(str(rel)); continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        imported.append(str(rel))
    report = {'imported': imported, 'conflicts': conflicts, 'rejected': rejected,
              'deferred_to_release': deferred}
    write_json(out / 'stage-report.json', report)
    print(json.dumps({'imported': len(imported), 'conflicts': conflicts, 'rejected': rejected}), flush=True)
    if conflicts or rejected:
        raise SystemExit(1)


def inventory(root, repo, out):
    out.mkdir(parents=True, exist_ok=True)
    groups = Counter(); sizes = Counter(); files = 0
    with (out / 'inventory.jsonl').open('w') as dest:
        for p in walk(root, {'medchem-rl', 'tmp'}, {out}):
            rel = p.relative_to(root); size = p.stat().st_size
            row = {'path': str(rel), 'bytes': size, 'group': rel.parts[0] if len(rel.parts) > 1 else 'root-files'}
            dest.write(json.dumps(row) + '\n')
            groups[row['group']] += 1; sizes[row['group']] += size; files += 1
            if files % 50000 == 0:
                print(json.dumps({'inventoried': files, 'last_group': row['group']}), flush=True)
    summary = {'files': files, 'bytes': sum(sizes.values()), 'groups': [
        {'name': n, 'files': groups[n], 'bytes': sizes[n]} for n in sorted(groups)],
        'excluded': ['credentials and credential files', 'private Codex homes/state',
            'installed virtual environments and node_modules', 'Git metadata',
            'bytecode and caches', 'transient lock files', 'tmp scratch/build duplicates',
            'symlinks (targets are retained separately when inside the included tree)']}
    write_json(out / 'inventory-summary.json', summary)
    print(json.dumps(summary), flush=True)


def pack(root, repo, out, group_filter):
    secrets = known_secrets(root)
    rows = [json.loads(x) for x in (out / 'inventory.jsonl').open()]
    groups = {}
    for row in rows:
        if not group_filter or row['group'] in group_filter:
            groups.setdefault(row['group'], []).append(row)
    limit = 1700 * 1024 * 1024
    def one_group(name, members):
        receipt = out / (name + '.receipt.json')
        if receipt.exists():
            old = json.loads(receipt.read_text())
            if all((out / x['name']).exists() and sha(out / x['name']) == x['sha256'] for x in old['assets']):
                print(json.dumps({'group': name, 'resumed': True}), flush=True)
                return old
        part, used, tar, archive, assets, omitted = 0, 0, None, None, [], []
        manifest = out / (name + '.files.jsonl')
        def close_part():
            if tar is not None:
                tar.close()
                assets.append({'name': archive.name, 'bytes': archive.stat().st_size, 'sha256': sha(archive)})
                assert assets[-1]['bytes'] < 2 * 1024 ** 3
                print(json.dumps({'completed_asset': assets[-1]}), flush=True)
        with manifest.open('w') as m:
            for number, row in enumerate(members):
                p = root / row['path']
                if not p.exists():
                    omitted.append({'path': row['path'], 'reason': 'no_longer_present'}); continue
                reason = scan(p, secrets)
                if reason:
                    omitted.append({'path': row['path'], 'reason': reason}); continue
                size = p.stat().st_size
                if size > limit:
                    raise RuntimeError('Individual file exceeds bundle limit: ' + row['path'])
                if tar is None or used + size > limit:
                    close_part(); part += 1; used = 0
                    archive = out / f'{name}.part-{part:03d}.tar.gz'
                    tar = tarfile.open(archive, 'w:gz', compresslevel=1)
                before = p.stat()
                # Hash and archive the same captured bytes. Very large binary files
                # are streamed; active-file changes are detected before completion.
                h = hashlib.sha256()
                class Reader:
                    def read(self, n=-1):
                        b = f.read(n); h.update(b); return b
                info = tar.gettarinfo(str(p), arcname=row['path'])
                info.uid = info.gid = 0; info.uname = info.gname = ''
                with p.open('rb') as f:
                    tar.addfile(info, Reader())
                after = p.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise RuntimeError('Source changed during snapshot: ' + row['path'])
                m.write(json.dumps({**row, 'sha256': h.hexdigest(), 'asset': archive.name}) + '\n')
                used += size
                if number % 20000 == 0:
                    print(json.dumps({'packing': name, 'file': number, 'of': len(members)}), flush=True)
        close_part()
        with tarfile.open(out / (name + '.manifest.tar.gz'), 'w:gz') as t:
            t.add(manifest, arcname=manifest.name)
        mp = out / (name + '.manifest.tar.gz')
        assets.append({'name': mp.name, 'bytes': mp.stat().st_size, 'sha256': sha(mp)})
        value = {'group': name, 'source_files': len(members), 'included_files': len(members)-len(omitted),
                 'assets': assets, 'omitted': omitted}
        write_json(receipt, value)
        print(json.dumps({'finished_group': name, 'assets': len(assets), 'omitted': len(omitted)}), flush=True)
        return value
    if len(groups) == 1:
        values = [one_group(*next(iter(groups.items())))]
    else:
        # Independent archive writers use processes: tiny gzip writes release
        # the GIL and otherwise make two Python tar writers stall one another.
        # This CLI is POSIX-only (fcntl above) and forks before starting threads.
        context = multiprocessing.get_context('fork')
        pending = iter(sorted(groups.items()))
        active = []
        exhausted = False
        try:
            while active or not exhausted:
                while len(active) < min(4, max(1, (os.cpu_count() or 2)//2)) and not exhausted:
                    try:
                        args = next(pending)
                    except StopIteration:
                        exhausted = True; break
                    worker = context.Process(target=one_group, args=args)
                    worker.start(); active.append(worker)
                for worker in list(active):
                    if not worker.is_alive():
                        worker.join(); active.remove(worker)
                        if worker.exitcode:
                            raise RuntimeError('Snapshot group worker failed; completed receipts are retained.')
                if active:
                    time.sleep(.1)
        finally:
            for worker in active:
                worker.terminate()
            for worker in active:
                worker.join()
        values = [json.loads(p.read_text()) for p in sorted(out.glob('*.receipt.json'))]
    write_json(out / 'bundle-index.json', {'groups': values, 'source_root': str(root), 'created_at_unix': time.time()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['stage', 'inventory', 'pack'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--group', action='append', default=[])
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == 'pack':
        with (a.out / 'packing.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock.write(str(os.getpid())); lock.flush()
            pack(a.root.resolve(), a.repo.resolve(), a.out.resolve(), a.group)
    else:
        globals()[a.mode](a.root.resolve(), a.repo.resolve(), a.out.resolve())


if __name__ == '__main__':
    main()
